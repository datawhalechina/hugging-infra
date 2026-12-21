"""Batched, length-bucketed response-only SFT for Qwen3-0.6B on Ascend 910B2."""

import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

from utils.course_protocol import read_rows


def schedule(records, cfg, seed):
    """Randomized step order across tasks, with short and long sequences batched separately."""
    rng = random.Random(seed)
    pools = defaultdict(list)
    for i, r in enumerate(records):
        pools[r["task_type"]].append(i)
    steps = []
    for task, width in cfg["batch_by_task"].items():
        group = pools[task]
        if len(group) != width * cfg["steps_by_task"][task]:
            raise ValueError(f"Unexpected {task} training count")
        rng.shuffle(group)
        group.sort(key=lambda i: records[i]["actual_token_counts"]["total_chat_tokens"] // 64)
        steps.extend((task, group[i : i + width]) for i in range(0, len(group), width))
    rng.shuffle(steps)
    if sorted(i for _, batch in steps for i in batch) != list(range(len(records))):
        raise ValueError("SFT schedule must visit each example exactly once")
    return steps


def learning_rate(cfg, step):
    total = cfg["steps_per_round"] * cfg["max_rounds"]
    warmup = cfg["warmup_steps"]
    if step < 1 or step > total:
        raise ValueError("SFT step out of range")
    fraction = (
        step / warmup
        if step <= warmup
        else 0.55 + 0.45 * math.cos(math.pi * (step - warmup) / (total - warmup))
    )
    return cfg["learning_rate"] * fraction


def backward_batch(policy, examples, pad_id, device, width, chunk):
    """Accumulate one logical batch without retaining the preceding microbatch graph."""
    import torch
    from utils.sft import collate_causal_examples, course_sft_response_mean

    if not examples or width < 1:
        raise ValueError("Expected a nonempty batch and positive microbatch width")
    loss, count = 0.0, 0
    for offset_in_batch in range(0, len(examples), width):
        part = examples[offset_in_batch : offset_in_batch + width]
        batch = collate_causal_examples(part, pad_id)
        batch = {k: v.to(device) for k, v in batch.items()}
        nll, tokens = course_sft_response_mean(policy, batch, chunk)
        if not torch.isfinite(nll):
            raise ValueError("Non-finite SFT loss")
        # Each example has equal weight, including a short last microbatch.
        scaled = nll * (len(part) / len(examples))
        scaled.backward()
        loss += float(scaled.detach())
        count += tokens
    return loss, count


def train(job, config):
    import torch

    from utils.course_worker import (
        algorithm_api,
        load_policy,
        optimizer_for,
        save_training,
    )

    cfg = config["sft"]
    ns = algorithm_api("sft")
    policy, tok = load_policy(job["model"], cfg["mode"], job.get("adapter"), rank=cfg["rank"])
    if policy.peft_config["default"].r != cfg["rank"]:
        raise ValueError("Unexpected LoRA rank")
    records = read_rows(job["panel"])
    if any(r.get("thinking_enabled") is not False or r.get("source_split") != "train" for r in records):
        raise ValueError("Expected visible Train solutions")
    steps = schedule(records, cfg, job["seed"])
    enc = [ns["encode_chat_example"](tok, r, cfg["max_length"]) for r in records]
    optimizer = optimizer_for(policy, job, cfg)
    device = policy.get_input_embeddings().weight.device
    start = time.perf_counter()
    offset = (job["round"] - 1) * cfg["steps_per_round"]
    if (
        offset
        and torch.load(job["trainer_state"], map_location="cpu", weights_only=True)[
            "optimizer_steps_total"
        ]
        != offset
    ):
        raise ValueError("Unexpected optimizer position")
    logs = []
    with (Path(job["output"]) / "training_curve.jsonl").open("x", encoding="utf8") as stream:
        for i, (task, indices) in enumerate(steps, 1):
            lr = learning_rate(cfg, offset + i)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            loss, count = backward_batch(
                policy, [enc[j] for j in indices], tok.pad_token_id, device,
                cfg["micro_batch_size"], config["projection_chunk_size"],
            )
            grad = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            log = dict(
                step=offset + i,
                task=task,
                lr=lr,
                examples=len(indices),
                tokens=count,
                nll=loss,
                norm=float(grad),
                elapsed=time.perf_counter() - start,
            )
            stream.write(json.dumps(log, allow_nan=False) + "\n")
            stream.flush()
            logs.append(log)
    summary = {
        task: sum(r["nll"] for r in logs if r["task"] == task) / steps
        for task, steps in cfg["steps_by_task"].items()
    }
    result = dict(
        status="completed",
        optimizer_steps=len(logs),
        training_seconds=time.perf_counter() - start,
        mean_window_loss=sum(r["nll"] for r in logs) / len(logs),
        mean_by_task=summary,
        assistant_training_tokens=sum(r["tokens"] for r in logs),
        records=len(enc),
    )
    return save_training(policy, tok, optimizer, job, result)
