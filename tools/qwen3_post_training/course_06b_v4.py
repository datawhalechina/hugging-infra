"""Post-SFT Equation curriculum, train-only rewards, and rule-token weights."""

import re
from collections import defaultdict

from utils.course_06b_v3 import equation_reward, witness_status


def score_online(rows, math):
    groups = defaultdict(list)
    for row in rows:
        r = equation_reward(row, math)
        row["reward_components"] = r
        r["combined_v3"] = r["combined"]
        r["witness_count"] = 0
        if not r["feasible"]:
            r["combined"] = 0.0
        else:
            examples, query = math["_numeric_verifier_parse"](row["original_prompt"])
            matches = [e for e, a in examples if e[2] == query[2]]
            for expr in matches[:1] + [query]:
                lines = [l for l in row["completion"].splitlines() if l.startswith(expr + ":")]
                if len(lines) == 1 and witness_status(lines[0], expr, r["rule"], math) == "verified":
                    r["witness_count"] += 1
            points = (
                8
                + 4 * int(r["executes"])
                + 3 * int(r["exact"])
                + int(r["official"])
                + r["witness_count"]
                + 2 * int(r["proof"] == "verified")
            )
            r["combined"] = points / 20
        groups[row["sample_id"]].append(r)
    return {
        "reward_mixed": sum(len({r["combined"] for r in g}) > 1 for g in groups.values()),
        "reward_positive": sum(any(r["combined"] > 0 for r in g) for g in groups.values()),
        "no_feasible": sum(not any(r["feasible"] for r in g) for g in groups.values()),
        "full_wrong_contrast": sum(
            any(r["combined"] == 1 for r in g) and any(not r["feasible"] for r in g)
            for g in groups.values()
        ),
        "full": sum(r["combined"] == 1 for g in groups.values() for r in g),
        "correct_infeasible": sum(r["exact"] and not r["feasible"] for g in groups.values() for r in g),
    }


def policy_weights(row, tokenizer, weight, device):
    """Increase actor weight only on the declared rule. Keep every action in the denominator."""
    import torch

    ids = row["completion_token_ids"]
    n = len(row["prompt_token_ids"]) - 1
    result = torch.ones((1, n + len(ids)), device=device, dtype=torch.float32)
    matches = list(re.finditer(r"^Rule:[ \t]*([a-z0-9_]+)[ \t]*$", row["completion"], re.MULTILINE))
    if len(matches) != 1:
        return result
    encoded = tokenizer(row["completion"], add_special_tokens=False, return_offsets_mapping=True)
    if encoded["input_ids"] != ids[: len(encoded["input_ids"])]:
        return result
    start, end = matches[0].span(1)
    for i, (l, r) in enumerate(encoded["offset_mapping"]):
        if l < end and r > start:
            result[0, n + i] = weight
    return result


def dev_key(metrics):
    q = metrics["equation_numeric"]
    # Same scale: one extra correct item, one extra exact rule-consistent item.
    return (q["correct"] + q["rule_consistent"], q["correct"], q["rule_consistent"], -q["truncated"])
