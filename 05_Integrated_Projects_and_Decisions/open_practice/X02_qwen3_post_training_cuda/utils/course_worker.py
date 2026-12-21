"""Isolated worker for supervised and preference training, sampling and scoring."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import time
from pathlib import Path

from utils.course_protocol import (
    check_protocol,
    digest,
    metrics,
    prompt_text,
    read,
    read_rows,
    write,
    write_rows,
)


def algorithm_api(method, chunk_size=192, settings=None):
    from utils import dpo, grpo, ppo, sft

    module = {"sft": sft, "ppo": ppo, "grpo": grpo, "dpo": dpo}[method]
    module.TOKEN_CHUNK_SIZE = chunk_size
    return vars(module)


def artifact_fingerprint(adapter):
    if not adapter:
        return {"kind": "base"}
    adapter = Path(adapter)
    return {p.name: digest(p) for p in sorted(adapter.glob("adapter_*")) if p.is_file()}


def training_mode(policy):
    """Keep decoder checkpointing active while retaining deterministic dropout."""
    import torch

    policy.train()
    for module in policy.modules():
        if isinstance(module, torch.nn.Dropout):
            module.eval()
    return policy


def load_policy(model_path, mode, adapter=None, *, rank=8):
    import torch
    from peft import (
        LoraConfig,
        PeftModel,
        get_peft_model,
        prepare_model_for_kbit_training,
    )
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    kwargs = {
        "local_files_only": True,
        "torch_dtype": torch.bfloat16,
        "device_map": {"": 0},
        "attn_implementation": "sdpa",
    }
    if mode == "nf4_qlora":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    elif mode != "bf16_lora":
        raise ValueError(mode)
    base = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
    base.config.use_cache = False
    if mode == "nf4_qlora":
        base = prepare_model_for_kbit_training(
            base, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        base.get_input_embeddings().to(dtype=torch.bfloat16)
        base.get_output_embeddings().to(dtype=torch.bfloat16)
    if adapter:
        policy = PeftModel.from_pretrained(base, str(adapter), is_trainable=True)
    else:
        policy = get_peft_model(
            base,
            LoraConfig(
                r=rank,
                lora_alpha=2 * rank,
                lora_dropout=0.0,
                bias="none",
                target_modules=[
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "gate_proj",
                    "up_proj",
                    "down_proj",
                ],
                task_type="CAUSAL_LM",
            ),
        )
    policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    policy.enable_input_require_grads()
    # Transformers skips decoder checkpointing in eval mode even with gradients.
    training_mode(policy)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return policy, tokenizer


def tensor_example(row, device):
    import torch

    prompt = row["prompt_token_ids"]
    response = row["completion_token_ids"]
    if not prompt or not response:
        raise ValueError("Empty rollout tokens")
    ids = torch.tensor([prompt + response], device=device)
    mask = torch.tensor([[0] * len(prompt) + [1] * len(response)], device=device)
    return ids, mask


def validate_training_rows(rows, job, c):
    import math

    allowed = c[job["method"]]["tasks"]
    if not rows:
        raise ValueError("Empty training rollout")
    for r in rows:
        if (
            r["task_type"] not in allowed
            or r.get("source_split") != "train"
            or r.get("fixture")
            or r.get("source") != c["inference_backend"] + "_rollout"
            or r["policy_version"] != job["policy_version"]
        ):
            raise ValueError("Wrong Train policy/task/source provenance")
        response = r["completion_token_ids"]
        prompt = r["prompt_token_ids"]
        old = r["behavior_logprobs"]
        if (
            not response
            or not prompt
            or len(response) != len(old)
            or not all(math.isfinite(x) for x in old)
        ):
            raise ValueError("Invalid sampled token/logprob alignment")
        if len(response) + len(prompt) > c["max_model_len"]:
            raise ValueError("Context overflow in training")
        if c.get("model_id") and job["method"] in ("ppo", "grpo"):
            if r.get("thinking_enabled") is not c["sampling"]["enable_thinking"]:
                raise ValueError("Mismatched rollout chat mode")
            if (
                r["max_tokens"] != c["online"]["rollout_cap"]
                or len(response) > r["max_tokens"]
                or r["finish_reason"] not in ("stop", "length")
                or r["truncated"] != (r["finish_reason"] == "length")
            ):
                raise ValueError("Invalid online sampling cap or termination")


def generate(job, c):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = read_rows(job["panel"])
    prior = read(Path(job["run"]) / "public_priors.json")
    rollout = job["kind"] == "rollout"
    decoding = c.get("sampling" if rollout else "evaluation", {})
    temperature = decoding.get("temperature", 1.0 if rollout else 0.6)
    top_p = decoding.get("top_p", 1.0 if rollout else 0.95)
    top_k = decoding.get("top_k", -1 if rollout else 20)
    tokenizer = AutoTokenizer.from_pretrained(job["model"], local_files_only=True)
    prompts = [
        r["diagnostic_prompts"][job["variant"]]
        if job["variant"] in ("catalogue", "given_rule", "P1", "P2", "P3", "P4", "P5")
        else prompt_text(r["prompt"], r["task_type"], job["variant"], prior)
        for r in rows
    ]
    contract = None
    rendered = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=decoding.get("enable_thinking", True),
        )
        for p in prompts
    ]
    caps = [job.get("cap") or c["eval_caps"][r["task_type"]] for r in rows]
    for text, cap in zip(rendered, caps):
        if len(tokenizer.encode(text, add_special_tokens=False)) + cap > c["max_model_len"]:
            raise ValueError("Context overflow: refuse silent prompt/completion truncation")
    start = time.perf_counter()
    backend = c["inference_backend"]
    graph_replays = 0
    graph_enabled = c.get("cuda_graph_decode", False)
    if graph_enabled:
        if backend != "transformers" or c.get("inference_cache_implementation") != "static":
            raise ValueError("Graph decode requires Transformers and a static cache")
        from utils.qwen_static_decode import graph_decode
    if backend != "transformers":
        raise ValueError(backend)
    if backend == "transformers":
        import torch
        from peft import PeftModel
        from transformers import GenerationConfig, LogitsProcessor

        class SampledLogprobs(LogitsProcessor):
            def __init__(self):
                self.previous = None
                self.selected = []

            def record(self, token_ids):
                if self.previous is not None:
                    selected = self.previous.gather(1, token_ids[:, -1:])
                    self.selected.append(
                        (selected - self.previous.logsumexp(dim=1, keepdim=True)).squeeze(1)
                    )

            def __call__(self, input_ids, scores):
                self.record(input_ids)
                self.previous = scores
                return scores

        kwargs = {
            "local_files_only": True,
            "torch_dtype": torch.bfloat16,
            "device_map": {"": 0},
            "attn_implementation": "sdpa",
        }
        model = AutoModelForCausalLM.from_pretrained(job["model"], **kwargs)
        eos_ids = model.generation_config.eos_token_id
        eos_ids = [eos_ids] if isinstance(eos_ids, int) else list(eos_ids)
        if job.get("adapter"):
            model = PeftModel.from_pretrained(model, job["adapter"], is_trainable=False)
        model.eval()
        device = next(model.parameters()).device
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        candidate_count = job.get("candidates", 1)
        grouped_caps = {}
        for index, cap in enumerate(caps):
            grouped_caps.setdefault((rows[index]["task_type"], cap), []).append(index)
        batch_size = max(
            1,
            (
                c["dpo_filter"]["inference_batch_size"]
                if not rollout and candidate_count > 1
                else c["inference_batch_size"]
            )
            // candidate_count,
        )
        batches = [
            (cap, indices[i : i + batch_size])
            for (_, cap), indices in grouped_caps.items()
            for i in range(0, len(indices), batch_size)
        ]
        raw_outputs = [None for _ in rows]
        with (Path(job["output"]) / "raw_partial_rows.jsonl").open("x", encoding="utf-8") as partial:
            batch_counts = {}
            for cap, indices in batches:
                if c.get("course_revision") in ("06b_v2", "06b_v3"):
                    # Different completion lengths in an earlier task or batch must
                    # not silently change the sampling stream for the next one.
                    task = rows[indices[0]]["task_type"]
                    batch_number = batch_counts.get(task, 0)
                    torch.manual_seed(job["seed"] + 100003 * batch_number)
                    batch_counts[task] = batch_number + 1
                texts = [rendered[index] for index in indices]
                encoded = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False)
                input_ids = encoded["input_ids"].to(device)
                attention = encoded["attention_mask"].to(device)
                repeated_inputs = input_ids.repeat_interleave(candidate_count, dim=0)
                repeated_attention = attention.repeat_interleave(candidate_count, dim=0)
                processor = SampledLogprobs()
                if rollout and (temperature, top_p, top_k) != (1.0, 1.0, -1):
                    raise ValueError("Course rollout uses the unfiltered model distribution")
                sampling = (
                    dict(temperature=temperature, top_p=top_p, top_k=max(0, top_k))
                    if temperature > 0
                    else {}
                )
                config = GenerationConfig(
                    max_new_tokens=cap,
                    do_sample=temperature > 0,
                    **sampling,
                    eos_token_id=eos_ids,
                    pad_token_id=tokenizer.pad_token_id,
                    use_cache=True,
                    cache_implementation=c.get("inference_cache_implementation"),
                    disable_compile=True,
                )
                decode = graph_decode(model) if graph_enabled else contextlib.nullcontext()
                format_context = contextlib.nullcontext()
                if c.get("post_sft_revision") == "06b_v4":
                    from utils.course_format_dpo import format_policy

                    format_context = format_policy(model, job.get("adapter"))
                with torch.inference_mode(), decode as graph, format_context:
                    generated = model.generate(
                        input_ids=repeated_inputs,
                        attention_mask=repeated_attention,
                        generation_config=config,
                        logits_processor=[processor] if rollout else [],
                    )
                    if graph is not None:
                        graph_replays += graph["replays"]
                    if rollout:
                        processor.record(generated)
                        logprobs = torch.stack(processor.selected, dim=1).cpu().tolist()
                sequences = generated[:, input_ids.shape[1] :].tolist()
                for local, index in enumerate(indices):
                    prompt_ids = input_ids[local][attention[local].bool()].tolist()
                    outputs = []
                    for candidate in range(candidate_count):
                        position = local * candidate_count + candidate
                        sequence = sequences[position]
                        end = next((i for i, t in enumerate(sequence) if t in eos_ids), None)
                        stopped = end is not None
                        ids = sequence[: end + 1] if stopped else sequence
                        lps = logprobs[position][: len(ids)] if rollout else []
                        outputs.append(
                            {
                                "text": tokenizer.decode(
                                    ids[:-1] if stopped else ids, skip_special_tokens=False
                                ),
                                "token_ids": ids,
                                "finish_reason": "stop" if stopped else "length",
                                "stop_reason": "eos" if stopped else None,
                                "logprobs": lps,
                            }
                        )
                    raw_outputs[index] = (prompt_ids, outputs)
                    partial.write(
                        json.dumps(
                            {"panel_index": index, "prompt_token_ids": prompt_ids, "outputs": outputs},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    partial.flush()
    result = []
    for original, rendered_prompt, (prompt_ids, outputs), cap in zip(rows, prompts, raw_outputs, caps):
        for k, out in enumerate(outputs):
            ids = list(out["token_ids"])
            lps = list(out.get("logprobs", []))
            result.append(
                {
                    "sample_id": str(original["id"]),
                    "prompt_id": str(original["id"]),
                    "source_split": original.get("split", "train"),
                    "task_type": original["task_type"],
                    "prompt": rendered_prompt,
                    "original_prompt": original["prompt"],
                    "expected_answer": original["answer"],
                    "completion": out["text"],
                    "prompt_token_ids": prompt_ids,
                    "completion_token_ids": ids,
                    "behavior_logprobs": lps,
                    "finish_reason": out["finish_reason"],
                    "stop_reason": out["stop_reason"],
                    "truncated": out["finish_reason"] == "length",
                    "max_tokens": cap,
                    "group_index": k,
                    "policy_version": job["policy_version"],
                    "source": backend + ("_rollout" if rollout else "_evaluation"),
                    "fixture": False,
                    "temperature": temperature,
                    "top_p": top_p,
                    "top_k": top_k,
                    "variant": job["variant"],
                    "seed": job["seed"],
                    "output_contract": contract,
                    "thinking_enabled": decoding.get("enable_thinking", True),
                }
            )
    if c.get("schema") == "qwen3-teaching/v2":
        from utils import scoring
        from utils.teaching_evaluation import score_completion

        official = vars(scoring)
        for row in result:
            row.update(score_completion(row, official))
        if c.get("gravity_process_audit") and any(r["task_type"] == "gravity" for r in result):
            from utils import solvers
            from utils.teaching_gravity import gravity_process

            proof = vars(solvers)
            for row in result:
                if row["task_type"] == "gravity":
                    row["gravity_process"] = gravity_process(
                        dict(row, prompt=row["original_prompt"]), proof
                    )
    write_rows(Path(job["output"]) / "rows.jsonl", result)
    seconds = time.perf_counter() - start
    extra = {}
    if graph_enabled:
        extra["cuda_graph_replays"] = graph_replays
    if c.get("schema") == "qwen3-teaching/v2":
        extra["rows_sha256"] = digest(Path(job["output"]) / "rows.jsonl")
        if rollout:
            from utils.teaching_evaluation import rollout_signal

            extra["signal"] = rollout_signal(result, rows, candidate_count)
            if c.get("course_revision") in ("06b_v2", "06b_v3"):
                from utils import solvers
                from utils.course_06b_v3 import score_for_revision

                extra["signal"]["equation_numeric"].update(score_for_revision(result, vars(solvers), c))
        else:
            from utils.teaching_evaluation import equation_strata

            extra["equation_strata"] = equation_strata(result, rows)
    return {
        "status": "completed",
        "backend": backend,
        "metrics": metrics(result),
        "records": len(result),
        **extra,
        "generation_seconds": seconds,
        "output_tokens_per_second": sum(len(r["completion_token_ids"]) for r in result) / seconds,
        "policy_fingerprint": artifact_fingerprint(job.get("adapter")),
    }


def optimizer_for(model, job, settings):
    import torch

    parameters = [p for p in model.parameters() if p.requires_grad]
    if "value_head_lr" in settings:
        parameters = [
            dict(params=[p for p in model.base_model.parameters() if p.requires_grad]),
            dict(params=list(model.value_head.parameters()), lr=settings["value_head_lr"]),
        ]
    optimizer = torch.optim.AdamW(parameters, lr=settings["learning_rate"])
    if job.get("trainer_state"):
        state = torch.load(job["trainer_state"], map_location="cpu", weights_only=True)
        if state.get("method") and state["method"] != job.get("method"):
            raise ValueError("Optimizer checkpoint belongs to a different algorithm")
        optimizer.load_state_dict(state["optimizer"])
    return optimizer


def alignment(policy, rows, chunk, output):
    """Audit exact sampled behavior denominators; never replace them with recomputed scores."""
    import torch

    from utils.low_memory_logprobs import causal_policy_logprobs

    device = policy.get_input_embeddings().weight.device
    stats = []
    signed = absolute = count = 0
    maximum = 0
    with torch.no_grad():
        for row in rows:
            ids, mask = tensor_example(row, device)
            lp = causal_policy_logprobs(policy, ids, None, chunk)[mask[:, 1:].bool()].float().cpu()
            old = torch.tensor(row["behavior_logprobs"])
            if lp.shape != old.shape or not torch.isfinite(old).all():
                raise ValueError("Invalid behavior denominator")
            diff = lp - old
            maximum = max(maximum, float(diff.abs().max()))
            signed += float(diff.sum())
            absolute += float(diff.abs().sum())
            count += diff.numel()
            stats.append(
                {
                    "id": row["sample_id"],
                    "group_index": row["group_index"],
                    "mean_abs_diff": float(diff.abs().mean()),
                    "max_abs_diff": float(diff.abs().max()),
                }
            )
    report = {
        "tokens": count,
        "mean_abs_diff": absolute / count,
        "max_abs_diff": maximum,
        "mean_signed_diff": signed / count,
        "rows": stats,
        "behavior_denominator": "original raw sampled logprobs",
    }
    # Aggregate drift also detects BF16/NF4 distribution changes and stale adapters.
    report["status"] = (
        "passed" if report["mean_abs_diff"] <= 0.15 and maximum <= 3.0 else "failed_alignment"
    )
    write(output / "alignment.json", report)
    if report["status"] != "passed":
        raise ValueError("Policy/behavior alignment failed; see alignment.json")
    return report


def sft_epoch(job, c):
    from utils.course_06b_sft import train

    return train(job, c)


def save_training(policy, tokenizer, optimizer, job, result, value_head=None):
    import torch

    result["decoder_memory_settings"] = {
        "training_mode": policy.get_base_model().model.training,
        "gradient_checkpointing_enabled": bool(policy.is_gradient_checkpointing),
        "use_cache": policy.config.use_cache,
    }
    output = Path(job["output"])
    adapter = output / "adapter"
    from utils.low_memory_logprobs import causal_policy_logprobs

    probe_ids = torch.tensor([[2, 3, 4, 5]], device=policy.get_input_embeddings().weight.device)
    policy.eval()
    with torch.no_grad():
        probe = causal_policy_logprobs(policy, probe_ids, None, 64).float().cpu().tolist()
    policy.save_pretrained(adapter)
    tokenizer.save_pretrained(adapter)
    write(
        output / "reload_probe.json",
        {
            "input_ids": probe_ids.cpu().tolist(),
            "logprobs": probe,
            "adapter_sha256": digest(adapter / "adapter_model.safetensors"),
        },
    )
    previous_steps = 0
    if job.get("trainer_state"):
        previous_steps = torch.load(job["trainer_state"], map_location="cpu", weights_only=True).get(
            "optimizer_steps_total", 0
        )
    total_steps = previous_steps + result.get("optimizer_steps", 0)
    torch.save(
        {
            "optimizer": optimizer.state_dict(),
            "optimizer_steps_total": total_steps,
            "method": job["method"],
            "parent_policy_version": job["policy_version"],
        },
        output / "trainer.pt",
    )
    if value_head is not None:
        torch.save(value_head.state_dict(), output / "value_head.pt")
    manifest = {
        "status": "completed",
        "adapter_path": str(adapter),
        "method": job["method"],
        "round": job["round"],
        "parent_policy_version": job["policy_version"],
        "policy_version": f"{job['method']}:round{job['round']}:{artifact_fingerprint(adapter)['adapter_model.safetensors'][:12]}",
        "parent_fingerprint": artifact_fingerprint(job.get("adapter")),
        "weights": artifact_fingerprint(adapter),
        "sft_reference": job.get("sft_adapter"),
        "base_model_path": job["model"],
        "trainer_state": str(output / "trainer.pt"),
        "value_head": str(output / "value_head.pt") if value_head is not None else None,
        "trainer_state_sha256": digest(output / "trainer.pt"),
        "value_head_sha256": digest(output / "value_head.pt") if value_head is not None else None,
        "optimizer_steps_total": total_steps,
        "optimizer_learning_rates": [g["lr"] for g in optimizer.param_groups],
        "effective_lora": {
            name: {
                "r": cfg.r,
                "lora_alpha": cfg.lora_alpha,
                "lora_dropout": cfg.lora_dropout,
                "target_modules": sorted(cfg.target_modules or []),
            }
            for name, cfg in policy.peft_config.items()
        },
    }
    write(output / "checkpoint.json", manifest)
    return dict(result, checkpoint=manifest)


def reload_check(job, c):
    """Separate fresh CUDA process: exercise saved Adapter and PPO Value Head."""
    import torch

    from utils.low_memory_logprobs import causal_policy_logprobs

    policy, _ = load_policy(job["model"], c[job["method"]]["mode"], job["adapter"])
    probe = read(Path(job["adapter"]).parent / "reload_probe.json")
    if digest(Path(job["adapter"]) / "adapter_model.safetensors") != probe["adapter_sha256"]:
        raise ValueError("Adapter changed after probe")
    policy.eval()
    device = policy.get_input_embeddings().weight.device
    if job["method"] == "dpo" and c.get("post_sft_revision") == "06b_v4":
        from utils.course_format_dpo import reload_format

        delta = reload_format(policy, job)
    else:
        with torch.no_grad():
            actual = (
                causal_policy_logprobs(policy, torch.tensor(probe["input_ids"], device=device), None, 64)
                .float()
                .cpu()
            )
        expected = torch.tensor(probe["logprobs"])
        delta = float((actual - expected).abs().max())
        torch.testing.assert_close(actual, expected, atol=0.01, rtol=1e-3)
    value_ok = None
    if job.get("value_head"):
        model = algorithm_api("ppo")["CausalLMValueHead"](policy)
        state = torch.load(job["value_head"], map_location=device, weights_only=True)
        model.value_head.load_state_dict(state)
        value_ok = all(torch.isfinite(p).all().item() for p in model.value_head.parameters())
        if not value_ok:
            raise ValueError("Nonfinite reloaded Value Head")
    return {
        "status": "completed",
        "reload_logprob_max_delta": delta,
        "value_head_reloaded": value_ok,
        "policy_fingerprint": artifact_fingerprint(job["adapter"]),
    }


def train_dpo(job, c):
    from utils.course_format_dpo import train_format
    from utils.teaching_evaluation import compression_pairs

    bank = Path(job["preference_bank"])
    if bank != Path(job["run"]) / "preferences" / f"dpo_{c['training_seeds'][0]}.jsonl":
        raise ValueError("Unregistered preferences")
    pairs, proof = compression_pairs(read_rows(bank), c["dpo"])
    if len(pairs) != c["dpo"]["minimum_pairs"] or proof["proof_passed"] != 2 * len(pairs):
        raise ValueError("Incomplete preference bank")
    write(Path(job["output"]) / "coverage.json", proof)
    return train_format(job, c, pairs)


def train_on_policy(job, c):
    import torch

    from utils.low_memory_logprobs import causal_policy_logprobs

    method = job["method"]
    settings = c[method]
    ns = algorithm_api(method, c["projection_chunk_size"], settings)
    output = Path(job["output"])
    if settings.get("reference_kl_coef", 0) != 0:
        raise ValueError(
            "Reference KL has no implemented frozen-reference path; only coefficient 0 is supported"
        )
    rows = read_rows(job["rollout"])
    validate_training_rows(rows, job, c)
    reward_ablation = settings.get("reward_ablation")
    if c.get("course_revision") in ("06b_v2", "06b_v3"):
        from utils import solvers
        from utils.course_06b_v3 import score_for_revision

        score_for_revision(rows, vars(solvers), c)
        reward_ablation = c["online"]["reward"]
        write_rows(
            output / "reward_audit.jsonl",
            [
                dict(id=r["sample_id"], candidate=r["group_index"], **r["reward_components"])
                for r in rows
            ],
        )
    policy, tokenizer = load_policy(job["model"], settings["mode"], job["adapter"])
    device = policy.get_input_embeddings().weight.device
    ns["TOKEN_CHUNK_SIZE"] = c["projection_chunk_size"]
    audit = alignment(policy, rows, c["projection_chunk_size"], output)
    if method == "ppo":
        if job.get("trainer_state") and not job.get("value_head"):
            raise ValueError("PPO optimizer resume requires the matching Value Head")
        model = ns["CausalLMValueHead"](policy)
        if job.get("value_head"):
            model.value_head.load_state_dict(
                torch.load(job["value_head"], map_location=device, weights_only=True)
            )
        elif "value_head_lr" in settings:
            torch.nn.init.zeros_(model.value_head.weight)
        optimizer = optimizer_for(model, job, settings)
        # Snapshot value estimates of the unchanged current policy before any update.
        rollouts = []
        all_adv = []
        counts = []
        old_predictions = []
        targets = []
        for row in rows:
            r = ns["build_ppo_rollout_from_records"]([row], model, tokenizer.pad_token_id)
            r = ns["course_ppo_outcome"](
                r, row, length_weight=settings.get("length_reward_weight", 0.15)
            )
            if reward_ablation:
                last = int(torch.nonzero(r.response_mask[0], as_tuple=False)[-1])
                r.rewards[0, last] = row["reward_components"]["combined"]
            rewards, values, dones, mask = ns["align_ppo_action_axis"](
                r.rewards, r.old_values, r.dones, r.response_mask
            )
            adv, returns = ns["compute_gae"](rewards, values, dones, mask)
            if "value_head_lr" in settings:
                old_predictions.append(values[mask.bool()].detach().cpu())
                targets.append(returns[mask.bool()].detach().cpu())
            all_adv.append(adv[mask.bool()].cpu())
            counts.append(int(mask.sum()))
            # Only small token vectors, not activation graphs; keep on CPU until its microbatch.
            for key in (
                "input_ids",
                "attention_mask",
                "response_mask",
                "old_logprobs",
                "old_values",
                "rewards",
                "dones",
            ):
                setattr(r, key, getattr(r, key).cpu())
            rollouts.append(r)
        adv = torch.cat(all_adv).to(device)
        stats = (adv.mean(), adv.var(unbiased=False))
        del adv
        logs = []
        steps = 0
        start = time.perf_counter()
        for k in range(0, len(rollouts), settings["gradient_accumulation"]):
            window = rollouts[k : k + settings["gradient_accumulation"]]
            denom = sum(counts[k : k + len(window)])
            optimizer.zero_grad(set_to_none=True)
            for i, r in enumerate(window, k):
                for key in (
                    "input_ids",
                    "attention_mask",
                    "response_mask",
                    "old_logprobs",
                    "old_values",
                    "rewards",
                    "dones",
                ):
                    setattr(r, key, getattr(r, key).to(device))
                scale = (
                    1 / len(window)
                    if settings.get("loss_reduction") == "sequence_mean"
                    else counts[i] / denom
                )
                if settings.get("rule_token_weight"):
                    from utils.course_06b_v4 import policy_weights

                    r.policy_weights = policy_weights(
                        rows[i], tokenizer, settings["rule_token_weight"], device
                    )
                logs.append(
                    ns["ppo_update"](
                        model,
                        optimizer,
                        r,
                        step_optimizer=False,
                        loss_scale=scale,
                        advantage_stats=stats,
                        entropy_coef=settings["entropy_coef"],
                        kl_coef=0.0,
                        clip_eps=settings.get("clip_eps", 0.2),
                        value_coef=settings.get("value_coef", 0.5),
                    )
                )
                if "value_head_lr" in settings:
                    logs[-1]["advantage_rms"] = logs[-1].pop("advantage_std")
                    logs[-1]["explained_variance"] = None
                for key in (
                    "input_ids",
                    "attention_mask",
                    "response_mask",
                    "old_logprobs",
                    "old_values",
                    "rewards",
                    "dones",
                ):
                    setattr(r, key, getattr(r, key).cpu())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            steps += 1
        result = {
            "status": "completed",
            "optimizer_steps": steps,
            "logs": logs,
            "training_seconds": time.perf_counter() - start,
            "outcomes": metrics(rows),
            "alignment": audit,
            "gamma": 1,
            "gae_lambda": 1,
            "reference_kl_coef": 0,
            "finite_horizon_length_limit_terminal": True,
            "includes_incorrect_and_truncated": True,
        }
        if "value_head_lr" in settings:
            from utils.course_06b_v2 import critic_summary

            result["critic_before_update"] = critic_summary(old_predictions, targets)
        return save_training(policy, tokenizer, optimizer, job, result, model.value_head)
    grouped = {}
    for row in rows:
        grouped.setdefault(row["sample_id"], []).append(row)
    ordered = []
    advantages = []
    variances = []
    group_audit = []
    for group in grouped.values():
        group.sort(key=lambda r: r["group_index"])
        if (
            len(group) != settings["candidates"]
            or len({r["group_index"] for r in group}) != settings["candidates"]
        ):
            raise ValueError("Incomplete GRPO group")
        rewards = torch.tensor(
            [[r["reward_components"]["combined"] for r in group]], dtype=torch.float32
        )
        adv, _, std = ns["group_advantage"](rewards)
        correct = sum(bool(r["correct"]) for r in group)
        group_audit.append(
            {
                "sample_id": group[0]["sample_id"],
                "task_type": group[0]["task_type"],
                "group_type": "all_correct"
                if correct == len(group)
                else ("all_wrong" if not correct else "mixed"),
                "rewards": rewards.flatten().tolist(),
                "advantages": adv.flatten().tolist(),
                "reward_mean": float(rewards.mean()),
                "reward_variance": float(std[0] ** 2),
                "reward_std_population": float(std[0]),
                "effective": bool(float(std[0]) > 1e-6),
                "components": [r.get("reward_components") for r in group],
            }
        )
        variances.append(float(std[0]))
        ordered += group
        advantages += adv.flatten().tolist()
    write(
        output / "group_reward_audit.json",
        {
            "groups": group_audit,
            "effective_group_ratio": sum(g["effective"] for g in group_audit) / len(group_audit),
            "normalization": "(reward-mean)/(population_std+1e-6); std<=1e-6 -> zero",
        },
    )
    if not any(v > 1e-6 for v in variances):
        return {
            "status": "no_group_signal",
            "optimizer_steps": 0,
            "group_stds": variances,
            "alignment": audit,
        }
    optimizer = optimizer_for(policy, job, settings)
    logs = []
    steps = 0
    start = time.perf_counter()
    for k in range(0, len(ordered), settings["gradient_accumulation"]):
        window = ordered[k : k + settings["gradient_accumulation"]]
        if c.get("schema") == "qwen3-teaching/v2" and not any(advantages[k : k + len(window)]):
            continue  # No policy signal: AdamW momentum/decay alone must not move the adapter.
        denom = sum(len(r["completion_token_ids"]) for r in window)
        optimizer.zero_grad(set_to_none=True)
        for i, row in enumerate(window, k):
            ids, mask = tensor_example(row, device)
            old = torch.zeros_like(ids[:, :-1], dtype=torch.float32)
            old[mask[:, 1:].bool()] = torch.tensor(row["behavior_logprobs"], device=device)
            new = causal_policy_logprobs(policy, ids, None, c["projection_chunk_size"])
            actor_mask = mask[:, 1:]
            if settings.get("rule_token_weight"):
                from utils.course_06b_v4 import policy_weights

                actor_mask = actor_mask * policy_weights(
                    row, tokenizer, settings["rule_token_weight"], device
                )
            result = ns["grpo_clip_loss"](
                old,
                new,
                torch.tensor([advantages[i]], device=device),
                actor_mask,
                clip_eps=settings.get("clip_eps", 0.2),
            )
            if not torch.isfinite(result["loss"]):
                raise ValueError("Nonfinite GRPO")
            weight = (
                1 / len(window)
                if settings.get("loss_reduction") == "sequence_mean"
                else len(row["completion_token_ids"]) / denom
            )
            (result["loss"] * weight).backward()
            logs.append(float(result["loss"].detach()))
            del new, result
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()
        steps += 1
    result = {
        "status": "completed",
        "optimizer_steps": steps,
        "losses": logs,
        "group_stds": variances,
        "training_seconds": time.perf_counter() - start,
        "alignment": audit,
        "reference_kl_coef": 0,
        "reward_definition": reward_ablation
        or f"correct complete: 1-{settings.get('length_reward_weight', 0.15)}*length/cap; otherwise 0",
        "outcomes": metrics(rows),
    }
    return save_training(policy, tokenizer, optimizer, job, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True, type=Path)
    args = parser.parse_args()
    job = read(args.job)
    output = Path(job["output"])
    output.mkdir(parents=True, exist_ok=True)
    os.environ["BASELINE_PHASE"] = "off"
    for key in list(os.environ):
        if key.startswith("RUN_"):
            os.environ[key] = "0"
    os.environ["QWEN3_MODEL_PATH"] = job["model"]
    c = check_protocol(Path(job["run"]))["config"]
    os.environ["QWEN3_MODEL_ID"] = c.get("model_id", "Qwen/Qwen3-0.6B")
    for key, sha in job.get("input_hashes", {}).items():
        if digest(job[key]) != sha:
            raise ValueError(f"Job input changed: {key}")
    for key in ("adapter", "sft_adapter"):
        if job.get(key) and artifact_fingerprint(job[key]) != job[key + "_fingerprint"]:
            raise ValueError(f"Adapter changed: {key}")
    import numpy as np
    import torch

    torch.manual_seed(job["seed"])
    np.random.seed(job["seed"])
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for this worker")
    # Allocator cap is an extra guard, not proof of device peak (vLLM uses other allocators).
    torch.cuda.set_per_process_memory_fraction(
        min(
            0.95,
            c["device_limit_bytes"]
            * c["allocator_fraction_of_limit"]
            / torch.cuda.get_device_properties(0).total_memory,
        )
    )

    started = time.perf_counter()
    try:
        if job["kind"] in ("evaluation", "rollout"):
            result = generate(job, c)
        else:
            if c.get("fused_training_sdpa"):
                from transformers.integrations import sdpa_attention

                # This Windows torch build lacks Flash SDPA. Repeat KV heads
                # through Transformers' existing path so efficient SDPA can
                # run without materializing the quadratic math attention matrix.
                sdpa_attention.use_gqa_in_sdpa = lambda mask, key: False
                torch.backends.cuda.enable_math_sdp(False)
            if job["kind"] == "reload":
                result = reload_check(job, c)
            elif job["method"] == "sft":
                result = sft_epoch(job, c)
            elif job["method"] == "dpo":
                result = train_dpo(job, c)
            else:
                result = train_on_policy(job, c)
        torch.cuda.synchronize()
        result.update(
            worker_wall_seconds=time.perf_counter() - started,
            torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            versions={
                "torch": torch.__version__,
                "transformers": __import__("transformers").__version__,
            },
            fused_training_sdpa=bool(
                c.get("fused_training_sdpa") and job["kind"] not in ("evaluation", "rollout")
            ),
            base_config_sha256=digest(Path(job["model"]) / "config.json"),
        )
        write(output / "result.json", result)
    except Exception as error:
        write(
            output / "result.json",
            {
                "status": "failed",
                "error": repr(error),
                "worker_wall_seconds": time.perf_counter() - started,
            },
        )
        raise


if __name__ == "__main__":
    main()
