from statistics import mean

from utils.course_06b_v3 import SHORT
from utils.gravity_consistency import first_consistent
from utils.teaching_evaluation import tune_key


def n_tokens(row):
    return len(row["completion_token_ids"])


def summarize(rows):
    return dict(
        n=len(rows),
        correct=sum(r["correct"] for r in rows),
        correct_ids=[r["sample_id"] for r in rows if r["correct"]],
        compact=sum(r["completion"].startswith(SHORT) for r in rows),
        truncated=sum(r["truncated"] for r in rows),
        verified=sum(r["gravity_process"]["status"] == "verified" for r in rows),
        mean_output_tokens=mean(map(n_tokens, rows)),
        lengths={r["sample_id"]: n_tokens(r) for r in rows},
        mean_correct_output_tokens=mean([n_tokens(r) for r in rows if r["correct"]] or [0]),
    )


def contrast(ref, result, c):
    ids = set(ref["lengths"])
    if ids != set(result["lengths"]) or len(ids) != ref["n"] or len(ids) != result["n"]:
        raise ValueError("Mismatched or duplicate sample IDs")
    a, b = set(ref["correct_ids"]), set(result["correct_ids"])
    common = sorted(a & b)
    ratio = result["mean_output_tokens"] / ref["mean_output_tokens"]
    before, after = [mean(m["lengths"][i] for i in common) if common else None for m in (ref, result)]
    passed = tune_key("dpo", {"gravity": result}, {"gravity": ref}, c) is not None
    return dict(
        gained=sorted(b - a),
        lost=sorted(a - b),
        kept=len(common),
        mean_ratio=ratio,
        common_before=before,
        common_after=after,
        common_ratio=after / before if before else None,
        eligible=passed,
        length_goal=ratio <= c["targets"]["gravity_length_ratio"],
    )


def choose(rows, parent, opts):
    """Only public prompts and unscored completions enter the selector."""
    k = opts["candidates"]
    if len(rows) != k * len(parent):
        raise ValueError("Missing candidate")
    result, trace = [], []
    for j, backup in enumerate(parent):
        group = rows[j * k : (j + 1) * k]
        if [x["group_index"] for x in group] != list(range(k)) or any(
            r[key] != backup[key] for r in group for key in ("sample_id", "prompt", "prompt_token_ids")
        ):
            raise ValueError("Unpaired candidate group")
        index, errors = first_consistent(
            backup["prompt"],
            [(r["completion"], r["finish_reason"]) for r in group],
            opts["max_relative_residual"],
        )
        selected = backup if index is None else group[index]
        result.append(selected)
        trace.append(
            dict(
                id=backup["sample_id"],
                index=index,
                residuals=errors,
                emitted=n_tokens(selected),
                candidates=sum(map(n_tokens, group)),
                backup=n_tokens(backup),
                source=selected["policy_version"],
            )
        )
    return result, trace


def evaluate_pools(parent, pools, c):
    opts = c["dpo_filter"]
    report = {}
    for name, rows in pools.items():
        selected, trace = choose(rows, parent, opts)
        report[name] = dict(
            output=summarize(selected),
            first_draw=summarize(rows[:: opts["candidates"]]),
            fallbacks=sum(t["index"] is None for t in trace),
            trace=trace,
            candidate_tokens=mean(t["candidates"] for t in trace),
            generated_tokens=mean(t["candidates"] + t["backup"] for t in trace),
        )
    report["vs_parent"] = contrast(summarize(parent), report["dpo"]["output"], c)
    report["vs_matched_sft"] = contrast(report["sft"]["output"], report["dpo"]["output"], c)
    return report
