"""DPO with a trainable first-action output head and the frozen V3 continuation.

For each response, only the first conditional changes. In the chosen versus
rejected log ratio the common log-normalizer cancels. The *full* sequence
DPO margin is therefore beta times the difference of the two head offsets.
Neither generation nor training inserts a prefix or changes the sampling mask.
"""

import shutil
from contextlib import contextmanager
from pathlib import Path

from utils.course_protocol import digest, read, write

HEAD = "adapter_format.safetensors"


def offsets(hidden, weight):
    import torch
    import torch.nn.functional as F

    return F.linear(F.normalize(hidden.float(), dim=-1), weight.to(dtype=torch.float32))


def pair_loss(hidden, weight, beta):
    import torch.nn.functional as F

    chosen, rejected = offsets(hidden, weight).unbind(-1)
    return -F.logsigmoid(beta * (chosen - rejected)).mean()


def load_head(adapter, device):
    from safetensors.torch import load_file

    path = Path(adapter) / HEAD
    data = load_file(str(path), device="cpu")
    return data["weight"].to(device), data["tokens"].tolist()


@contextmanager
def format_policy(model, adapter):
    """Only the prefill step is changed. Decode is the unmodified frozen model."""
    if not adapter or not (Path(adapter) / HEAD).is_file():
        yield
        return
    head = model.get_output_embeddings()
    weight, tokens = load_head(adapter, head.weight.device)
    applied = False

    def adjust(module, args, logits):
        nonlocal applied
        if applied:
            return logits
        applied = True
        scores = logits.float().clone()
        scores[:, -1, tokens] += offsets(args[0][:, -1], weight)
        return scores

    hook = head.register_forward_hook(adjust)
    try:
        yield
        if not applied:
            raise RuntimeError("Format head was not used at prefill")
    finally:
        hook.remove()


def probe(model, adapter, prompt):
    import torch

    x = torch.tensor([prompt], device=model.get_input_embeddings().weight.device)
    _, tokens = load_head(adapter, x.device)
    with torch.no_grad(), format_policy(model, adapter):
        scores = model(input_ids=x, use_cache=False).logits[0, -1].float()
        return scores.log_softmax(-1)[tokens].cpu().tolist()


def reload_format(policy, job):
    import torch

    path = Path(job["adapter"])
    saved = read(path.parent / "reload_probe.json")
    actual = probe(policy, path, saved["prompt"])
    delta = max(abs(a - b) for a, b in zip(actual, saved["logprobs"], strict=True))
    torch.testing.assert_close(
        torch.tensor(actual), torch.tensor(saved["logprobs"]), rtol=0.001, atol=0.01
    )
    return delta


def pair_inputs(pairs):
    processed = []
    ids = None
    for pair in pairs:
        a, b = pair["chosen"], pair["rejected"]
        prompt = a["prompt_token_ids"]
        current = [r["completion_token_ids"][0] for r in (a, b)]
        if (
            not prompt
            or prompt != b["prompt_token_ids"]
            or len(set(current)) != 2
            or (ids is not None and current != ids)
            or any(
                r["source_split"] != "train" or not r["proof_audit"]["verified"] or not r["correct"]
                for r in (a, b)
            )
        ):
            raise ValueError("Expected two verified Train continuations differing at the first token")
        ids = current
        processed.append(prompt)
    if not processed:
        raise ValueError("No preference pairs")
    return processed, ids


def train_format(job, c, pairs):
    import torch
    from safetensors.torch import save_file

    from utils.course_worker import artifact_fingerprint, load_policy

    settings = c["dpo"]
    prompts, tokens = pair_inputs(pairs)
    out = Path(job["output"])
    parent = Path(job["sft_adapter"])
    model, _ = load_policy(job["model"], settings["mode"], parent)
    model.eval()
    model.requires_grad_(False)
    model.gradient_checkpointing_disable()
    core = model.get_base_model()
    device = model.get_input_embeddings().weight.device
    prior = Path(job["adapter"])
    if digest(parent / "adapter_model.safetensors") != digest(prior / "adapter_model.safetensors"):
        raise ValueError("Frozen parent has changed")
    weight = torch.nn.Parameter(torch.zeros(2, core.config.hidden_size, device=device))
    opt = torch.optim.SGD([weight], lr=settings["learning_rate"])
    start = 0
    if job.get("trainer_state"):
        prev, idx = load_head(prior, device)
        state = torch.load(job["trainer_state"], weights_only=True, map_location="cpu")
        start = state["optimizer_steps_total"]
        if (
            idx != tokens
            or state["method"] != "dpo"
            or start != settings["checkpoint_steps"][job["round"] - 2]
        ):
            raise ValueError("DPO resume mismatch")
        with torch.no_grad():
            weight.copy_(prev)
        opt.load_state_dict(state["optimizer"])
    features = []
    with torch.no_grad():
        for prompt in prompts:
            x = torch.tensor([prompt], device=device)
            features.append(
                core.model(input_ids=x, use_cache=False).last_hidden_state[0, -1].float().clone()
            )
    logs = []
    for batch in torch.stack(features).split(settings["gradient_accumulation"]):
        opt.zero_grad(set_to_none=True)
        loss = pair_loss(batch, weight, settings["beta"])
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_([weight], 1.0, error_if_nonfinite=True)
        opt.step()
        logs.append(
            {"optimizer_step": start + len(logs) + 1, "loss": float(loss.detach()), "norm": float(norm)}
        )
    from utils.course_protocol import write_rows

    write_rows(out / "training_curve.jsonl", logs)
    end = start + len(logs)
    if end != settings["checkpoint_steps"][job["round"] - 1]:
        raise ValueError("DPO checkpoint schedule mismatch")
    adapter = out / "adapter"
    adapter.mkdir()
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        shutil.copyfile(parent / name, adapter / name)
    save_file(
        {"weight": weight.detach().cpu().contiguous(), "tokens": torch.tensor(tokens)},
        str(adapter / HEAD),
    )
    values = probe(model, adapter, prompts[0])
    weights = artifact_fingerprint(adapter)
    write(
        out / "reload_probe.json",
        {
            "prompt": prompts[0],
            "logprobs": values,
            "adapter_sha256": weights["adapter_model.safetensors"],
        },
    )
    statepath = out / "trainer.pt"
    torch.save({"method": "dpo", "optimizer_steps_total": end, "optimizer": opt.state_dict()}, statepath)
    cp = {
        "status": "completed",
        "adapter_path": str(adapter),
        "method": "dpo",
        "round": job["round"],
        "policy_version": f"dpo:round{job['round']}:{weights[HEAD][:12]}",
        "parent_policy_version": job["policy_version"],
        "parent_fingerprint": job["adapter_fingerprint"],
        "weights": weights,
        "sft_reference": str(parent),
        "base_model_path": job["model"],
        "trainer_state": str(statepath),
        "trainer_state_sha256": digest(statepath),
        "value_head": None,
        "value_head_sha256": None,
        "optimizer_steps_total": end,
        "optimizer_learning_rates": [settings["learning_rate"]],
        "effective_lora": read(parent.parent / "checkpoint.json")["effective_lora"],
    }
    write(out / "checkpoint.json", cp)
    if artifact_fingerprint(parent) != job["sft_adapter_fingerprint"]:
        raise ValueError("DPO reference changed")
    return {
        "status": "completed",
        "pairs": len(pairs),
        "optimizer_steps": len(logs),
        "checkpoint": cp,
        "reference_weights_unchanged": True,
        "objective": "DPO frozen continuation",
        "training_curve": logs,
        "trainable_parameters": weight.numel(),
        "first_tokens": tokens,
    }
