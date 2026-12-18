"""Single-card labs. Each step uses a fresh model and never changes local weights."""

import torch

from utils.course_protocol import ROOT, TASKSET, read, read_rows
from utils.course_worker import load_policy
from utils.sft import collate_causal_examples, course_sft_response_mean, encode_chat_example


def sample_batch(tokenizer, target, rows):
    cfg = read(ROOT / "configs/course.json")["sft"]
    examples = [encode_chat_example(tokenizer, row, cfg["max_length"]) for row in rows]
    batch = collate_causal_examples(examples, tokenizer.pad_token_id)
    return {key: tensor.to(target) for key, tensor in batch.items()}


def smoke(model_path):
    """Run one full response-masked SFT update and verify a LoRA B matrix changed."""
    cfg = read(ROOT / "configs/course.json")
    torch.manual_seed(cfg["seed"])
    model, tok = load_policy(model_path, "bf16_lora", rank=cfg["sft"]["rank"])
    target = model.get_input_embeddings().weight.device
    rows = read_rows(TASKSET / "sft.jsonl")
    sample = min(rows, key=lambda row: row["actual_token_counts"]["total_chat_tokens"])
    batch = sample_batch(tok, target, [sample])
    params = [p for p in model.parameters() if p.requires_grad]
    weight = next(p for name, p in model.named_parameters() if "lora_B" in name)
    before = weight.detach().clone()
    opt = torch.optim.AdamW(params, lr=cfg["sft"]["learning_rate"], foreach=False)
    loss, count = course_sft_response_mean(model, batch, cfg["projection_chunk_size"])
    if not torch.isfinite(loss) or count <= 0:
        raise ValueError("Invalid supervised loss or empty completion")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True, foreach=False)
    opt.step()
    delta = (weight.detach() - before).abs().max().item()
    if not 0 < delta < float("inf"):
        raise ValueError("LoRA weights did not update correctly")
    return dict(device=str(target), tokens=count, loss=loss.item(), grad_norm=norm.item(), max_delta=delta)
