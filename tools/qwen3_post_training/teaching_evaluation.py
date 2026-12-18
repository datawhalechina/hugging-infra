"""Training-signal diagnostics and paired teaching endpoints."""

from __future__ import annotations

import statistics
from collections import Counter, defaultdict

from utils.course_protocol import TASKS
from utils.scoring import score_completion
from utils.teaching_gravity import gravity_process


def equation_strata(responses, panel):
    labels = {
        r["id"]: r["public_equation_status"] for r in panel if r["task_type"] == "equation_numeric"
    }
    counts = {}
    for r in responses:
        if r["sample_id"] in labels:
            item = counts.setdefault(labels[r["sample_id"]], {"correct": 0, "n": 0})
            item["correct"] += r["correct"]
            item["n"] += 1
    return counts


def equation_qualified(metrics):
    return metrics["n"] == 40 and metrics["correct"] >= 12


def rollout_signal(rows, panel, candidates):
    expected = {str(r["id"]): r for r in panel}
    groups = defaultdict(list)
    for r in rows:
        key = r["sample_id"]
        if key not in expected or (r["task_type"], r["source_split"]) != (
            expected[key]["task_type"],
            "train",
        ):
            raise ValueError("Unexpected Train rollout identity")
        groups[key].append(r)
    if set(groups) != set(expected):
        raise ValueError("Missing Train prompt")
    by_task = {}
    for key, group in groups.items():
        if sorted(r["group_index"] for r in group) != list(range(candidates)):
            raise ValueError("Missing or duplicate candidate")
        good = sum(r["correct"] for r in group)
        item = by_task.setdefault(
            expected[key]["task_type"],
            dict(
                groups=0, correct=0, responses=0, all_wrong=0, mixed=0, all_correct=0, generated_tokens=0
            ),
        )
        item["groups"] += 1
        item["responses"] += candidates
        item["correct"] += good
        item["all_wrong" if not good else "all_correct" if good == candidates else "mixed"] += 1
        item["generated_tokens"] += sum(len(r["completion_token_ids"]) for r in group)
    return by_task


def compact_gravity_steps(reference):
    """Express an all-observation OLS fit through its two sufficient statistics."""
    t = reference["trace"]
    return (
        f"S = sum(t^2*d) = {t['sum_t_squared_d']:.12g}\n"
        f"T = sum(t^4) = {t['sum_t_fourth']:.12g}\n"
        f"g = 2*S/T = {t['g_ols']:.12g}\n"
        f"Query t = {t['query_t']}\n"
        f"d = 0.5*g*t^2 = {t['query_raw']:.12g}"
    )


def valid_compact_gravity(row, proof):
    audit = gravity_process(row, proof)
    return audit["version"] == "compact_ols" and audit["status"] == "verified"


def compression_pairs(rows, settings):
    from utils import scoring, solvers
    from utils.dpo import gravity_nl_preference_pairs

    proof, official = vars(solvers), vars(scoring)
    reasons = Counter()
    passed = 0
    summaries = []
    for row in rows:
        row.update(score_completion(row, official))
        audit = gravity_process(row, proof)
        verified = audit["status"] == "verified"
        row["proof_audit"] = {"verified": verified, "status": audit["status"]}
        reasons.update(audit["reasons"])
        passed += verified
        summaries.append(
            dict(
                id=row["sample_id"],
                candidate=row["group_index"],
                correct=row["correct"],
                tokens=len(row["completion_token_ids"]),
                verified=verified,
                proof=audit["version"],
                status=audit["status"],
                reasons=audit["reasons"],
            )
        )
    pairs = gravity_nl_preference_pairs(
        rows, min_gap=settings["min_gap_tokens"], min_fraction=settings["min_gap_fraction"]
    )
    return pairs, dict(
        candidates=len(rows),
        proof_passed=passed,
        failed_checks=dict(reasons),
        eligible_prompts=len(pairs),
        per_candidate=summaries,
    )


def tune_key(method, metrics, sft_metrics, config):
    """Maximize on Tune only. Returning None makes a checkpoint ineligible."""
    if config.get("post_sft_revision") == "06b_v4" and method in ("grpo", "ppo"):
        from utils.course_06b_v4 import dev_key

        return dev_key(metrics)
    if config.get("course_revision") in ("06b_v2", "06b_v3"):
        from utils.course_06b_v2 import practical_key

        key = practical_key(method, metrics, sft_metrics, config)
        if config["course_revision"] == "06b_v3" and key is not None:
            g = metrics.get("gravity", {})
            if method == "sft":
                return (key[0] + g["correct"], *key)
            if method == "dpo":
                parent = sft_metrics["gravity"]
                ids = set(parent["correct_ids"])
                kept = [g["lengths"][i] for i in ids if i in g["correct_ids"]]
                if (
                    not ids
                    or len(kept) != len(ids)
                    or statistics.mean(kept) >= parent["mean_correct_output_tokens"]
                    or g["mean_output_tokens"] >= parent["mean_output_tokens"]
                ):
                    return None
        return key
    if method == "dpo":
        current, parent = metrics["gravity"], sft_metrics["gravity"]
        if (
            current["accuracy"]
            < parent["accuracy"] - config["targets"]["accuracy_noninferiority_margin"]
        ):
            return None
        return (-current["mean_output_tokens"], current["accuracy"])
    tasks = TASKS if method == "sft" else config["online"]["tasks"]
    scores = [metrics[t]["accuracy"] for t in tasks]
    key = (statistics.mean(scores), min(scores))
    if method == "sft" and config.get("model_id"):
        # At equal macro and worst-task accuracy, favor the online prerequisite.
        key += (metrics["equation_numeric"]["accuracy"], -sum(metrics[t]["truncated"] for t in tasks))
    return key
