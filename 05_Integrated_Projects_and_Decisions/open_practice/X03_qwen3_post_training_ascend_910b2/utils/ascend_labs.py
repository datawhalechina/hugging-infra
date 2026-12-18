"""Single-card labs. Each step uses a fresh model and never changes local weights."""

import torch

from utils.course_protocol import ROOT, TASKSET, read, read_rows
from utils.course_worker import load_base, load_policy
from utils.smoke import sample_batch, smoke


def preview(model_path, variants, limit=16):
    """Short greedy continuations. These do not contribute to the experiment report."""
    from transformers import AutoTokenizer, GenerationConfig

    model = load_base(model_path).eval()
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    results = {}
    cfg = GenerationConfig(max_new_tokens=limit, do_sample=False, use_cache=True,
                           cache_implementation="dynamic", disable_compile=True,
                           eos_token_id=model.generation_config.eos_token_id, pad_token_id=tok.pad_token_id)
    with torch.inference_mode():
        for key, question in variants.items():
            text = tok.apply_chat_template([{"role": "user", "content": question}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
            inputs = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
            y = model.generate(**inputs, generation_config=cfg)
            width = inputs.input_ids.shape[1]
            results[key] = dict(prompt_tokens=width, prefix=tok.decode(y[0, width:].cpu().tolist()))
    return results


def format_step(model_path, prompt, beta):
    """Freeze Qwen and fit a first-action head on a verified preference pair."""
    from utils.course_format_dpo import pair_loss

    model = load_base(model_path).eval().requires_grad_(False)
    x = torch.tensor([prompt], device=model.device)
    with torch.no_grad():
        h = model.model(input_ids=x, use_cache=False).last_hidden_state[:, -1].float()
    weight = torch.nn.Parameter(torch.zeros(2, h.shape[1], device=h.device))
    optimizer = torch.optim.SGD([weight], lr=1.5)
    loss = pair_loss(h, weight, beta)
    loss.backward()
    optimizer.step()
    after = pair_loss(h, weight, beta)
    if not after.item() < loss.item():
        raise ValueError("Expected an improvement on this pair")
    return dict(before=loss.item(), after=after.item(), device=str(h.device))


def online_step(model_path, method, count=8):
    """A one-action bandit on two possible first tokens. Fresh on-policy samples only."""
    from utils.course_format_dpo import pair_inputs
    from utils.teaching_evaluation import compression_pairs
    from utils.ppo import CausalLMValueHead, ppo_clip_loss, value_loss
    from utils.grpo import group_advantage, grpo_clip_loss

    if method not in ("ppo", "grpo"):
        raise ValueError(method)
    cfg = read(ROOT / "configs/course.json")
    pairs, _ = compression_pairs(read_rows(TASKSET / "dpo.jsonl"), cfg["dpo"])
    prompts, tokens = pair_inputs(pairs)
    torch.manual_seed(cfg["seed"])
    model, _ = load_policy(model_path, "bf16_lora", rank=cfg["sft"]["rank"])
    target = model.get_input_embeddings().weight.device
    x = torch.tensor([prompts[0]], device=target)
    if method == "ppo":
        actor = CausalLMValueHead(model)
        hidden, values = actor.hidden_and_values(x)
    else:
        actor = model
        hidden = model.get_base_model().model(input_ids=x, use_cache=False).last_hidden_state
    scores = model.get_output_embeddings()(hidden[:, -1]).float()[:, tokens]
    logp = (scores / 4.0).log_softmax(-1)
    draws = torch.multinomial(logp.detach().exp(), count, replacement=True)
    reward = (draws == 0).float()
    current = logp.gather(1, draws).T
    old = current.detach().clone()
    mask = torch.ones_like(current)
    report = {"method": method, "device": str(target), "rewards": reward[0].tolist()}
    if method == "ppo":
        value = values[:, -1:].expand_as(current)
        advantage = reward.T - value.detach()
        policy = ppo_clip_loss(old, current, advantage, mask)["policy_loss"]
        critic = value_loss(value, reward.T, mask)
        loss = policy + cfg["ppo"]["value_coef"] * critic
        report.update(value_loss=critic.item())
    else:
        adv, _, std = group_advantage(reward)
        if std.item() <= 1e-6:
            return dict(report, updated=False, reason="zero group variance")
        loss = grpo_clip_loss(old, current, adv[0], mask)["loss"]
    trainable = [p for p in actor.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=cfg[method]["learning_rate"], foreach=False)
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True, foreach=False)
    if not torch.isfinite(loss) or grad.item() == 0:
        raise ValueError("Expected a finite loss and a learning signal")
    optimizer.step()
    return dict(report, updated=True, loss=loss.item(), grad_norm=grad.item())
