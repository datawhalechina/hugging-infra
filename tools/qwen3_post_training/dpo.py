from __future__ import annotations

import torch
import torch.nn.functional as F

DPO_BETA = 0.3


def token_logprobs_from_logits(logits: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
    """Return log p(token_t | token_<t) with shape [batch, time-1]."""
    if logits.ndim != 3 or input_ids.ndim != 2 or logits.shape[:2] != input_ids.shape:
        raise ValueError("logits [B,T,V] and input_ids [B,T] must align")
    log_probs = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
    return log_probs.gather(-1, input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)


def sequence_logprob(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    response_mask: torch.Tensor,
    length_normalize: bool = False,
) -> torch.Tensor:
    token_logprobs = token_logprobs_from_logits(logits, input_ids)
    mask = response_mask[:, 1:].to(token_logprobs.dtype)
    values = (token_logprobs * mask).sum(dim=-1)
    if length_normalize:
        values = values / mask.sum(dim=-1).clamp_min(1.0)
    return values


def dpo_loss(
    policy_chosen_logp: torch.Tensor,
    policy_rejected_logp: torch.Tensor,
    reference_chosen_logp: torch.Tensor,
    reference_rejected_logp: torch.Tensor,
    beta: float = DPO_BETA,
) -> dict[str, torch.Tensor]:
    chosen_advantage = policy_chosen_logp - reference_chosen_logp
    rejected_advantage = policy_rejected_logp - reference_rejected_logp
    logits = beta * (chosen_advantage - rejected_advantage)
    loss = -F.logsigmoid(logits).mean()
    return {
        "loss": loss,
        "preference_logits": logits.detach(),
        "chosen_reward_margin": (beta * chosen_advantage).detach(),
        "rejected_reward_margin": (beta * rejected_advantage).detach(),
    }


def gravity_nl_preference_pairs(rollouts, min_gap=64, min_fraction=0.20):
    """One shortest/longest correct complete independently verified pair/task."""
    from collections import defaultdict

    grouped = defaultdict(list)
    for row in rollouts:
        if row["task_type"] != "gravity":
            raise ValueError("Gravity DPO-B only")
        grouped[row["sample_id"]].append(row)
    pairs = []
    for sample_id, rows in sorted(grouped.items()):
        if len({tuple(r["prompt_token_ids"]) for r in rows}) != 1:
            raise ValueError("Prompt Token IDs differ")
        if len({r["policy_version"] for r in rows}) != 1:
            raise ValueError("Policy fingerprint differs")
        good = sorted(
            [
                r
                for r in rows
                if r["correct"]
                and r["finish_reason"] == "stop"
                and not r["truncated"]
                and r["proof_audit"]["verified"]
            ],
            key=lambda r: (len(r["completion_token_ids"]), r["group_index"]),
        )
        if len(good) < 2:
            continue
        chosen, rejected = good[0], good[-1]
        gap = len(rejected["completion_token_ids"]) - len(chosen["completion_token_ids"])
        if gap < min_gap or gap < min_fraction * len(rejected["completion_token_ids"]):
            continue
        pairs.append(
            {
                "sample_id": sample_id,
                "task_type": "gravity",
                "chosen": chosen,
                "rejected": rejected,
                "preference_reason": "DPO-B correct_complete_short_over_correct_complete_long",
                "length_gap": gap,
                "length_fraction": gap / len(rejected["completion_token_ids"]),
            }
        )
    return pairs
