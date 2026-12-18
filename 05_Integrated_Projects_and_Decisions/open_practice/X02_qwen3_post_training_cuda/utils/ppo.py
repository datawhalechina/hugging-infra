from __future__ import annotations

import time
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

GAMMA = GAE_LAMBDA = 1.0
PPO_CLIP_EPS = CLIP_EPS = 0.2
VALUE_COEF = 0.5
KL_COEF = ENTROPY_COEF = 0.0
PPO_MICRO_BATCH = 1
OFFICIAL_VERIFIER_VERSION = "official_nvidia_metric_v3"
TOKEN_CHUNK_SIZE = 192


@dataclass
class PPORollout:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    response_mask: torch.Tensor
    old_logprobs: torch.Tensor
    old_values: torch.Tensor
    rewards: torch.Tensor
    dones: torch.Tensor
    policy_version: str
    verifier_version: str
    finish_reason: str
    truncated: bool
    task_type: str
    sample_id: str
    source: str = "unknown"
    verified_correct: bool = False


def validate_rollout_alignment(rollout: PPORollout) -> None:
    shapes = [
        rollout.input_ids.shape,
        rollout.attention_mask.shape,
        rollout.response_mask.shape,
        rollout.old_logprobs.shape,
        rollout.old_values.shape,
        rollout.rewards.shape,
        rollout.dones.shape,
    ]
    if len({tuple(shape) for shape in shapes}) != 1:
        raise ValueError(f"rollout tensors are misaligned: {shapes}")
    if rollout.input_ids.ndim != 2:
        raise ValueError("rollout tensors must have shape [B,T]")
    if not torch.all((rollout.response_mask == 0) | (rollout.response_mask == 1)):
        raise ValueError("response_mask must be binary")
    if not torch.all((rollout.attention_mask == 0) | (rollout.attention_mask == 1)):
        raise ValueError("attention_mask must be binary")
    if not torch.all(rollout.response_mask <= rollout.attention_mask):
        raise ValueError("response_mask cannot include padding")
    if not torch.all(rollout.dones <= rollout.response_mask):
        raise ValueError("done can only occur on a response token")
    if torch.any(rollout.dones.sum(dim=1) > 1):
        raise ValueError("each sequence can have at most one observed EOS")
    if rollout.truncated and torch.any(rollout.dones > 0):
        raise ValueError("a length-truncated rollout cannot claim an observed EOS")


def outcome_reward(
    correct: bool | torch.Tensor, response_mask: torch.Tensor, task_type: str
) -> torch.Tensor:
    """Put the binary outcome reward on each row's final valid Response token."""
    if response_mask.ndim == 1:
        response_mask = response_mask.unsqueeze(0)
    reward = torch.zeros_like(response_mask, dtype=torch.float32)
    correct_values = torch.as_tensor(correct, dtype=torch.bool, device=response_mask.device).reshape(-1)
    if correct_values.numel() == 1 and response_mask.size(0) > 1:
        correct_values = correct_values.expand(response_mask.size(0))
    if correct_values.numel() != response_mask.size(0):
        raise ValueError("correct must have one value per rollout row")
    for row_index in range(response_mask.size(0)):
        active_positions = torch.nonzero(response_mask[row_index].bool(), as_tuple=False).flatten()
        if active_positions.numel():
            reward[row_index, int(active_positions[-1])] = float(correct_values[row_index])
    return reward


def _recompute(function, *args):
    if torch.is_grad_enabled() and any(isinstance(x, torch.Tensor) and x.requires_grad for x in args):
        return checkpoint(function, *args, use_reentrant=False)
    return function(*args)


def _effective_attention_mask(mask):
    # Fully valid sequences need only the model causal mask; preserve real padding.
    # BF16 autocast at NF4 forward sites is separately required for efficient SDPA.
    return None if mask is None or bool(torch.all(mask == 1)) else mask


def _selected_logprob(logits, labels):
    z = logits.float()
    return z.gather(-1, labels.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(z, dim=-1)


def _token_entropy(logits):
    z = logits.float()
    log_z = torch.logsumexp(z, dim=-1)
    return log_z - (torch.exp(z - log_z.unsqueeze(-1)) * z).sum(-1)


def token_logprobs(logits, input_ids, chunk_size=TOKEN_CHUNK_SIZE):
    """logits[t] predicts token[t+1]; never allocate full FP32 log-softmax."""
    if logits.shape[:2] != input_ids.shape or input_ids.size(1) < 2:
        raise ValueError("Token/label alignment error")
    if chunk_size < 1:
        raise ValueError("Invalid chunk size")
    return torch.cat(
        [
            _recompute(
                _selected_logprob,
                logits[:, s : min(s + chunk_size, logits.size(1) - 1)],
                input_ids[:, s + 1 : min(s + chunk_size, logits.size(1) - 1) + 1],
            )
            for s in range(0, logits.size(1) - 1, chunk_size)
        ],
        dim=1,
    )


def entropy_from_logits(logits, response_mask, chunk_size=TOKEN_CHUNK_SIZE):
    if logits.shape[:2] != response_mask.shape:
        raise ValueError("Entropy mask alignment error")
    if chunk_size < 1:
        raise ValueError("Invalid chunk size")
    # Normalize ONCE by global valid-token count, never mean of chunk means.
    total = logits.new_zeros((), dtype=torch.float32)
    for s in range(0, logits.size(1), chunk_size):
        block = _recompute(_token_entropy, logits[:, s : s + chunk_size])
        total = total + (block * response_mask[:, s : s + chunk_size]).sum()
    return total / response_mask.sum().clamp_min(1e-8)


def projected_policy_statistics(hidden, lm_head, labels, response_mask, chunk_size=TOKEN_CHUNK_SIZE):
    """Checkpoint projection as well: dense [B,T,V] logits never exist in Training."""
    if hidden.shape[:2] != labels.shape or labels.shape != response_mask.shape:
        raise ValueError("Projected action axis mismatch")

    def block_statistics(h, y):
        logits = lm_head(h)
        return _selected_logprob(logits, y), _token_entropy(logits)

    logprobs, entropy_sum = [], hidden.new_zeros((), dtype=torch.float32)
    for s in range(0, hidden.size(1), chunk_size):
        lp, h = _recompute(
            block_statistics, hidden[:, s : s + chunk_size], labels[:, s : s + chunk_size]
        )
        logprobs.append(lp)
        entropy_sum = entropy_sum + (h * response_mask[:, s : s + chunk_size]).sum()
    return torch.cat(logprobs, dim=1), entropy_sum / response_mask.sum().clamp_min(1e-8)


def masked_mean(values: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    mask = mask.to(values.dtype)
    return (values * mask).sum() / mask.sum().clamp_min(eps)


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    response_mask: torch.Tensor,
    gamma: float = GAMMA,
    lam: float = GAE_LAMBDA,
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        rewards.shape != values.shape
        or rewards.shape != dones.shape
        or rewards.shape != response_mask.shape
    ):
        raise ValueError("rewards, values, dones and response_mask must share [B,T]")
    batch, time_steps = rewards.shape
    mask = response_mask.to(rewards.dtype)
    if gamma == 1.0 and lam == 1.0:
        # One contiguous response, terminal at EOS or the finite horizon.
        active = response_mask.bool()
        ends = active & ~torch.cat([active[:, 1:], torch.zeros_like(active[:, :1])], dim=1)
        if torch.all(ends.sum(1) <= 1) and not torch.any(dones.bool() & ~ends):
            returns = (rewards * mask).flip(1).cumsum(1).flip(1) * mask
            return (returns - values) * mask, returns
    advantages = torch.zeros_like(rewards)
    next_advantage = torch.zeros(batch, device=rewards.device, dtype=rewards.dtype)
    for t in reversed(range(time_steps)):
        valid = mask[:, t]
        next_valid = mask[:, t + 1] if t + 1 < time_steps else torch.zeros_like(valid)
        nonterminal = (1.0 - dones[:, t].to(rewards.dtype)) * next_valid
        next_value = values[:, t + 1] if t + 1 < time_steps else torch.zeros_like(values[:, t])
        delta = (rewards[:, t] + gamma * next_value * nonterminal - values[:, t]) * valid
        next_advantage = delta + gamma * lam * nonterminal * next_advantage
        next_advantage = next_advantage * valid
        advantages[:, t] = next_advantage
    returns = (advantages + values) * mask
    return advantages, returns


def normalize_masked(values: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    mean = masked_mean(values, mask)
    variance = masked_mean((values - mean) ** 2, mask)
    return ((values - mean) / torch.sqrt(variance + eps)) * mask.to(values.dtype)


def ppo_clip_loss(
    old_logprobs: torch.Tensor,
    new_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    clip_eps: float = PPO_CLIP_EPS,
) -> dict[str, torch.Tensor]:
    ratio = torch.exp(new_logprobs - old_logprobs)
    if not torch.isfinite(ratio).all():
        raise ValueError("Nonfinite policy ratio; refuse silent gradient clipping in log space")
    unclipped = ratio * advantages
    clipped_ratio = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps)
    clipped = clipped_ratio * advantages
    objective = torch.minimum(unclipped, clipped)
    clip_fraction = ((ratio - clipped_ratio).abs() > 1e-8).to(torch.float32)
    return {
        "policy_loss": -masked_mean(objective, response_mask),
        "ratio": ratio.detach(),
        "clip_fraction": masked_mean(clip_fraction, response_mask),
    }


def value_loss(values: torch.Tensor, returns: torch.Tensor, response_mask: torch.Tensor) -> torch.Tensor:
    return masked_mean((values - returns.detach()) ** 2, response_mask)


def approx_kl(
    old_logprobs: torch.Tensor, new_logprobs: torch.Tensor, response_mask: torch.Tensor
) -> torch.Tensor:
    return masked_mean(old_logprobs - new_logprobs, response_mask)


def explained_variance(
    values: torch.Tensor, returns: torch.Tensor, response_mask: torch.Tensor
) -> torch.Tensor:
    mask = response_mask.bool()
    y, y_pred = returns.detach()[mask], values.detach()[mask]
    if y.numel() < 2 or torch.var(y) < 1e-8:
        return torch.tensor(0.0, device=values.device)
    return 1.0 - torch.var(y - y_pred) / torch.var(y)


class CausalLMValueHead(nn.Module):
    """Value at full-sequence position t estimates the state before token t+1.

    The scalar head is deliberately colocated with the backbone and kept in
    FP32. Hidden states are cast to the head dtype before the matmul, so a
    BF16/NF4 base model never receives a mismatched-device or mismatched-dtype
    linear operation.
    """

    def __init__(self, base_model):
        super().__init__()
        self.base_model = base_model
        hidden_size = int(base_model.config.hidden_size)
        base_parameter = next(base_model.parameters())
        self.value_head = nn.Linear(hidden_size, 1, bias=False).to(
            device=base_parameter.device, dtype=torch.float32
        )

    def hidden_and_values(self, input_ids, attention_mask=None):
        # Qwen3ForCausalLM.model retains injected PEFT LoRA layers. No causal-LM
        # projection and no output_hidden_states tuple are constructed here.
        causal = self.base_model.get_base_model()
        hidden = causal.model(
            input_ids=input_ids,
            attention_mask=_effective_attention_mask(attention_mask),
            output_hidden_states=False,
            use_cache=False,
            return_dict=True,
        ).last_hidden_state
        self.last_hidden_dtype = str(hidden.dtype)
        # Value Head stays FP32 even inside BF16 autocast.
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            values = self.value_head(hidden.float()).squeeze(-1)
        return hidden, values

    def forward(self, input_ids, attention_mask=None, response_mask=None):
        if hasattr(self.base_model, "get_base_model"):
            hidden, values = self.hidden_and_values(input_ids, attention_mask)
            if response_mask is not None:
                logprobs, entropy = projected_policy_statistics(
                    hidden[:, :-1],
                    self.base_model.get_output_embeddings(),
                    input_ids[:, 1:],
                    response_mask[:, 1:],
                )
                return {"logprobs": logprobs, "entropy": entropy, "values": values}
            return {"logits": self.base_model.get_output_embeddings()(hidden), "values": values}
        # CPU dtype fixture and small dense reference only.
        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        self.last_hidden_dtype = str(outputs.hidden_states[-1].dtype)
        hidden = outputs.hidden_states[-1].to(device=self.value_head.weight.device, dtype=torch.float32)
        return {"logits": outputs.logits, "values": self.value_head(hidden).squeeze(-1)}

    def values_only(self, input_ids, attention_mask=None):
        return self.hidden_and_values(input_ids, attention_mask)[1]


def align_response_mask(response_mask: torch.Tensor) -> torch.Tensor:
    # The token at position t is predicted by logits at position t-1.
    return response_mask[:, 1:].to(torch.float32)


def align_ppo_action_axis(
    rewards: torch.Tensor,
    old_values: torch.Tensor,
    dones: torch.Tensor,
    response_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Align all rollout fields to actions predicting token positions 1..T-1."""
    shapes = {tuple(value.shape) for value in (rewards, old_values, dones, response_mask)}
    if len(shapes) != 1 or rewards.ndim != 2 or rewards.size(1) < 2:
        raise ValueError("PPO full-sequence tensors must share [B,T] with T>=2")
    # Hidden state t predicts token t+1; reward/done/mask live on token t+1.
    return rewards[:, 1:], old_values[:, :-1], dones[:, 1:], response_mask[:, 1:].to(torch.float32)


def ppo_update(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    rollout: PPORollout,
    clip_eps: float = PPO_CLIP_EPS,
    value_coef: float = VALUE_COEF,
    entropy_coef: float = ENTROPY_COEF,
    kl_coef: float = KL_COEF,
    step_optimizer: bool = True,
    loss_scale: float = 1.0,
    advantage_stats=None,
) -> dict[str, float]:
    if kl_coef != 0:
        raise ValueError("Reference KL is not implemented; old-policy drift is diagnostic only")
    validate_rollout_alignment(rollout)
    model.train()
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.eval()
    started = time.perf_counter()
    if rollout.input_ids.is_cuda:
        torch.cuda.synchronize()
    if isinstance(model, CausalLMValueHead) and hasattr(model.base_model, "get_base_model"):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = model(
                rollout.input_ids, rollout.attention_mask, response_mask=rollout.response_mask
            )
    else:
        outputs = model(rollout.input_ids, rollout.attention_mask)
    values = outputs["values"]
    new_logprobs = (
        outputs["logprobs"]
        if "logprobs" in outputs
        else token_logprobs(outputs["logits"], rollout.input_ids)
    )  # [B,T-1], actions for token positions 1..T-1
    old_logprobs = rollout.old_logprobs[:, 1:]
    action_rewards, action_old_values, action_dones, action_mask = align_ppo_action_axis(
        rollout.rewards, rollout.old_values, rollout.dones, rollout.response_mask
    )
    advantages, returns = compute_gae(action_rewards, action_old_values, action_dones, action_mask)
    if advantage_stats is None:
        advantages = normalize_masked(advantages, action_mask)
    else:
        mean, variance = advantage_stats
        advantages = ((advantages - mean) / torch.sqrt(variance + 1e-8)) * action_mask
    actor_mask = action_mask * getattr(rollout, "policy_weights", 1.0)
    policy = ppo_clip_loss(old_logprobs, new_logprobs, advantages, actor_mask, clip_eps)
    # The value at hidden position t estimates the state before action token t+1.
    current_action_values = values[:, :-1]
    value = value_loss(current_action_values, returns, action_mask)
    entropy = (
        outputs["entropy"]
        if "entropy" in outputs
        else entropy_from_logits(outputs["logits"][:, :-1, :], action_mask)
    )
    kl = approx_kl(old_logprobs, new_logprobs, action_mask)
    total = policy["policy_loss"] + value_coef * value - entropy_coef * entropy + kl_coef * kl
    if not torch.isfinite(total):
        raise ValueError("Non-finite PPO objective")
    if step_optimizer:
        optimizer.zero_grad(set_to_none=True)
    if rollout.input_ids.is_cuda:
        torch.cuda.synchronize()
    forward_seconds = time.perf_counter() - started
    backward_started = time.perf_counter()
    (total * loss_scale).backward()
    if rollout.input_ids.is_cuda:
        torch.cuda.synchronize()
    backward_seconds = time.perf_counter() - backward_started
    if step_optimizer:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    return {
        "forward_seconds": forward_seconds,
        "backward_seconds": backward_seconds,
        "total_loss": float(total.detach()),
        "policy_loss": float(policy["policy_loss"].detach()),
        "value_loss": float(value.detach()),
        "entropy": float(entropy.detach()),
        "approx_kl": float(kl.detach()),
        "clip_fraction": float(policy["clip_fraction"].detach()),
        "advantage_mean": float(masked_mean(advantages, action_mask).detach()),
        "advantage_std": float(torch.sqrt(masked_mean(advantages**2, action_mask)).detach()),
        "explained_variance": float(
            explained_variance(current_action_values, returns, action_mask).detach()
        ),
        "action_tokens": float(action_mask.sum().detach()),
    }


def build_ppo_rollout_from_records(
    records: list[dict[str, object]], actor_critic: nn.Module, pad_token_id: int = 0
) -> PPORollout:
    if not records:
        raise ValueError("empty PPO rollout")
    if len(records) != PPO_MICRO_BATCH:
        raise ValueError("PPO micro-batch must be 1")
    sequences, prompt_lengths, completion_lengths, old_logprob_rows = [], [], [], []
    rewards_correct = []
    for record in records:
        prompt_ids, completion_ids = (
            list(record["prompt_token_ids"]),
            list(record["completion_token_ids"]),
        )
        if not prompt_ids:
            raise ValueError("PPO rollout missing prompt_token_ids")
        if len(completion_ids) != len(record["behavior_logprobs"]):
            raise ValueError("PPO behavior Logprob alignment error")
        sequences.append(prompt_ids + completion_ids)
        prompt_lengths.append(len(prompt_ids))
        completion_lengths.append(len(completion_ids))
        old_logprob_rows.append([float(v) for v in record["behavior_logprobs"]])
        rewards_correct.append(bool(record["correct"]))
    max_len = max(map(len, sequences))
    batch = len(sequences)
    device = next(actor_critic.parameters()).device
    input_ids = torch.full((batch, max_len), int(pad_token_id), dtype=torch.long, device=device)
    attention_mask = torch.zeros((batch, max_len), dtype=torch.long, device=device)
    response_mask = torch.zeros((batch, max_len), dtype=torch.long, device=device)
    old_logprobs = torch.zeros((batch, max_len), dtype=torch.float32, device=device)
    dones = torch.zeros((batch, max_len), dtype=torch.float32, device=device)
    for row, (sequence, prompt_len, completion_len, old_values, record) in enumerate(
        zip(sequences, prompt_lengths, completion_lengths, old_logprob_rows, records)
    ):
        input_ids[row, : len(sequence)] = torch.tensor(sequence, dtype=torch.long, device=device)
        attention_mask[row, : len(sequence)] = 1
        response_mask[row, prompt_len : len(sequence)] = 1
        if old_values:
            old_logprobs[row, prompt_len : prompt_len + completion_len] = torch.tensor(
                old_values, dtype=torch.float32, device=device
            )
        if record.get("finish_reason") == "stop" and not record.get("truncated") and completion_len:
            dones[row, prompt_len + completion_len - 1] = 1
    rewards = outcome_reward(
        torch.tensor(rewards_correct, device=device), response_mask, str(records[0]["task_type"])
    )
    with torch.no_grad():
        actor_critic.eval()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            old_values = actor_critic.values_only(input_ids, attention_mask).detach()
    rollout = PPORollout(
        input_ids,
        attention_mask,
        response_mask,
        old_logprobs,
        old_values,
        rewards,
        dones,
        str(records[0].get("policy_version", "unknown")),
        OFFICIAL_VERIFIER_VERSION,
        str(records[0].get("finish_reason", "unknown")),
        bool(any(record.get("truncated") for record in records)),
        str(records[0]["task_type"]),
        str(records[0]["sample_id"]),
    )
    origins = {r.get("source") for r in records}
    rollout.source = (
        records[0]["source"]
        if (
            len(origins) == 1
            and origins <= {"vllm_rollout", "transformers_rollout"}
            and not any(r.get("fixture") for r in records)
        )
        else "unknown"
    )
    rollout.verified_correct = all(
        bool(record.get("correct"))
        and not record.get("truncated")
        and record.get("finish_reason") == "stop"
        for record in records
    )
    validate_rollout_alignment(rollout)
    return rollout


def course_ppo_outcome(rollout, record, length_weight=0.15):
    # Every sampled outcome is eligible, including incorrect/truncated answers.
    length = len(record["completion_token_ids"])
    cap = int(record["max_tokens"])
    correct = bool(record["correct"]) and not record["truncated"]
    reward = (1.0 - length_weight * min(length / cap, 1.0)) if correct else 0.0
    rollout.rewards.zero_()
    positions = torch.nonzero(rollout.response_mask[0], as_tuple=False).flatten()
    rollout.rewards[0, int(positions[-1])] = reward
    # GAE masks the unobserved next state. Never overwrite an observed state value.
    return rollout
