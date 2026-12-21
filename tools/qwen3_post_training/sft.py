from __future__ import annotations

import torch
import torch.nn.functional as F

max_length = 1408


def encode_chat_example(
    tokenizer, record: dict[str, object], max_length: int = max_length
) -> dict[str, list[int]]:
    messages = [{"role": "user", "content": str(record["prompt"])}]
    thinking = record.get("thinking_enabled", True)
    if thinking:
        content = str(record["completion"])
        if record.get("trace_type") == "full_trace":
            content = "Final answer:" + content.split("\nFinal answer:", 1)[-1]
        assistant = {
            "role": "assistant",
            "content": content,
            "reasoning_content": str(record.get("reasoning", "")),
        }
    else:
        # Keep every worked step visible. The empty thinking block belongs to the masked prefix.
        assistant = {"role": "assistant", "content": str(record["completion"]), "reasoning_content": ""}
    prompt_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking
    )
    full_text = tokenizer.apply_chat_template(
        messages + [assistant], tokenize=False, add_generation_prompt=False, enable_thinking=thinking
    )
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False).input_ids
    if getattr(tokenizer, "eos_token", None) and full_text.endswith(tokenizer.eos_token + "\n"):
        full_text = full_text[:-1]  # Stop supervision at EOS, just like DPO and generation.
    full_ids = tokenizer(full_text, add_special_tokens=False).input_ids
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError("Chat Template 未形成可定位的 Prompt 前缀，请检查 Tokenizer 配置")
    completion_ids = full_ids[len(prompt_ids) :]
    if not thinking and (
        not prompt_text.endswith("<think>\n\n</think>\n\n")
        or full_text != prompt_text + assistant["content"] + tokenizer.eos_token
    ):
        raise ValueError("Non-thinking chat must preserve the visible solution through EOS")
    if not completion_ids:
        raise ValueError("assistant completion 为空")
    if len(full_ids) > max_length:
        raise ValueError(
            f"SFT trace has {len(full_ids)} tokens > MAX_LENGTH={max_length}; refuse truncated teacher completion"
        )
    input_ids = prompt_ids + completion_ids
    prompt_length = min(len(prompt_ids), len(input_ids))
    labels = [-100] * prompt_length + input_ids[prompt_length:]
    if not any(label != -100 for label in labels):
        raise ValueError("截断后没有可训练的 Completion Token")
    return {"input_ids": input_ids, "labels": labels, "prompt_length": prompt_length}


def collate_causal_examples(
    examples: list[dict[str, list[int]]], pad_token_id: int
) -> dict[str, torch.Tensor]:
    max_len = max(len(example["input_ids"]) for example in examples)
    input_ids, labels, attention_mask = [], [], []
    for example in examples:
        pad = max_len - len(example["input_ids"])
        input_ids.append(example["input_ids"] + [pad_token_id] * pad)
        labels.append(example["labels"] + [-100] * pad)
        attention_mask.append([1] * len(example["input_ids"]) + [0] * pad)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
    }


def masked_sft_loss_stats(logits: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Return summed next-token CE and the number of valid assistant tokens."""
    if logits.ndim != 3 or labels.ndim != 2 or logits.shape[:2] != labels.shape:
        raise ValueError("logits must be [batch,time,vocab], labels must be [batch,time]")
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    valid_tokens = int(shift_labels.ne(-100).sum().item())
    if valid_tokens == 0:
        return shift_logits.sum() * 0.0, 0
    loss_sum = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction="sum",
    )
    return loss_sum, valid_tokens


def course_sft_response_mean(model, batch, chunk_size=192):
    """先对每条回答取平均，再对批次取平均。只为有效回答位置计算词表投影。"""
    from utils.low_memory_logprobs import supervised_response_loss

    return supervised_response_loss(
        model, batch["input_ids"], batch["attention_mask"], batch["labels"], chunk_size
    )
