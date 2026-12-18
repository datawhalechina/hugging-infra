"""Train-only V3 curriculum, independent visible proof checks and preference schedule."""

import re
from collections import defaultdict
from math import fsum, isclose, isfinite

from utils.course_06b_v2 import compact_ols
from utils.course_06b_v2 import equation_reward as v2_reward

SHORT = "t²d t⁴ | S T"
LONG = "Fit every observation. Accumulate S=sum(t^2*d) and T=sum(t^4) in order."


def gravity_steps(ref, compact):
    """The same contributions and running totals are present on both sides of each pair."""
    lines = [SHORT if compact else LONG]
    ss, tt = [], []
    for p in ref["trace"]["public_observations"]:
        t, d = p["time"], p["distance"]
        u, v = p["t_squared_d"], p["t_fourth"]
        ss.append(u)
        tt.append(v)
        s, total = fsum(ss), fsum(tt)
        if compact:
            lines.append(f"{u:.8g} {v:.8g} | {s:.8g} {total:.8g}")
        else:
            lines.append(f"{t}^2*{d}={u:.8g}, {t}^4={v:.8g} | running S={s:.8g}, T={total:.8g}")
    lines.append(compact_ols(ref))
    return "\n".join(lines)


def gravity_check(steps, ref):
    """Verify each displayed value against independent public data. Never fill missing cells."""
    from utils.teaching_gravity import NUMBER, compact_fit

    lines = steps.strip().splitlines()
    if not lines or lines[0] not in (SHORT, LONG) or len(lines) != len(ref["examples"]) + 6:
        return "unverifiable", {"missing": "observation or summary"}
    ss, tt = [], []
    num = f"({NUMBER})"
    for i, ((t, d), line) in enumerate(zip(ref["examples"], lines[1:-5], strict=True), 1):
        x, y = float(t), float(d)
        ss.append(x * x * y)
        tt.append(x**4)
        expected = [ss[-1], tt[-1], fsum(ss), fsum(tt)]
        if lines[0] == SHORT:
            pattern = rf"{num} {num} \| {num} {num}"
        else:
            pattern = rf"{num}\^2\*{num}={num}, {num}\^4={num} \| running S={num}, T={num}"
            expected = [x, y, ss[-1], x, *expected[1:]]
        match = re.fullmatch(pattern, line, re.IGNORECASE)
        if not match:
            return "unverifiable", {"unparsed": i}
        for j, (value, target) in enumerate(zip(map(float, match.groups()), expected, strict=True)):
            if not isfinite(value) or not isclose(value, target, rel_tol=1e-6):
                return "contradictory", {"incorrect_row": i, "column": j}
    return compact_fit("\n".join(lines[-5:]), ref)


def dpo_window(pairs, settings, k):
    """Split one verified bank without repeating any training pair."""
    ends = settings["checkpoint_steps"]
    batch = settings["gradient_accumulation"]
    if not 1 <= k <= len(ends) or ends[-1] * batch != len(pairs):
        raise ValueError("DPO schedule and registered bank disagree")
    start = 0 if k == 1 else ends[k - 2] * batch
    return pairs[start : ends[k - 1] * batch]


def family(rule):
    return re.sub(r"_[mp]1$", "", rule)


def candidate_names(rule):
    base = family(rule)
    if base in ("add", "mul", "flip_add", "flip_mul"):
        other = base[5:] if base.startswith("flip_") else "flip_" + base
        return [b + suffix for b in sorted((base, other)) for suffix in ("", "_m1", "_p1")]
    for group in (
        ("join", "join_swap"),
        ("maxmodmin", "flip_maxmodmin"),
        ("sub", "absdiff", "absdiff_prefix", "flip_absdiff"),
        ("flip_sub_prefix", "flip_sub_suffix", "flip_absdiff_prefix", "flip_absdiff_suffix"),
    ):
        if rule in group:
            return group
    raise ValueError(rule)


def comparisons(rule, matches, math):
    """Compare related rules on public examples before declaring the rule."""
    active = list(candidate_names(rule))
    lines = []
    for expr, target in matches:
        values = {r: math["_numeric_verify_output"](r, expr) for r in active}
        if values[rule] != target:
            raise ValueError("Selected rule contradicts its public example")
        lines.append(f"Compare {expr}: " + " ".join(f"{r}={v}" for r, v in values.items()))
        active = [r for r, v in values.items() if v == target]
        if len(active) == 1:
            break
    return lines


def witness_status(line, expr, rule, math):
    """Check the operands, operation, intermediate value and formatted result."""
    w = math["sft_next_numeric_witness"](expr, rule)
    expected = math["_numeric_verify_output"](rule, expr)
    if w["output"] != expected:
        raise ValueError("Equation witnesses disagree")
    body = line.removeprefix(expr + ":").strip()
    if " -> " not in body or "=" not in body:
        return "unverifiable"
    raw, result = body.rsplit(" -> ", 1)
    if "=" not in raw:
        return "unverifiable"
    operation, number = raw.rsplit("=", 1)

    def normalize(s):
        return "".join(s.split()).replace("×", "*").replace("−", "-")

    if (
        normalize(operation) != normalize(w["arithmetic"])
        or number.strip() != str(w["value"])
        or result.strip() != expected
    ):
        return "contradictory"
    return "verified"


def equation_proof(row, math, rule):
    examples, query = math["_numeric_verifier_parse"](row["original_prompt"])
    matches = [(e, a) for e, a in examples if e[2] == query[2]]
    if not matches:
        return "unverifiable"
    lines = row["completion"].strip().splitlines()
    prefix = [f"Query {query}. Matching examples:", *(f"{e} = {a}" for e, a in matches)]
    if lines[: len(prefix)] != prefix:
        return "unverifiable"
    expected = comparisons(rule, matches, math)
    tail = lines[len(prefix) :]
    if len(tail) != len(expected) + 4 or tail[len(expected)] != f"Rule: {rule}":
        return "unverifiable"
    if tail[: len(expected)] != expected:
        return "contradictory"
    for expr, line in zip((matches[0][0], query), tail[-3:-1], strict=True):
        if not line.startswith(expr + ":"):
            return "unverifiable"
        status = witness_status(line, expr, rule, math)
        if status != "verified":
            return status
    return "verified"


def equation_reward(row, math):
    r = v2_reward(row, math)
    status = equation_proof(row, math, r["rule"]) if r["feasible"] else "infeasible"
    r["proof"] = status
    # A correct answer alone earns at most 0.10. A full point needs a verified derivation.
    points = (
        int(r["official"]) + int(r["exact"]) + 8 * r["feasible"] + 4 * (r["feasible"] and r["executes"])
    )
    r["combined"] = (points + 6 * (status == "verified")) / 20
    return r


def score_rollout(rows, math):
    groups = defaultdict(list)
    for row in rows:
        row["reward_components"] = equation_reward(row, math)
        groups[row["sample_id"]].append(row["reward_components"])
    return {
        "reward_mixed": sum(len({r["combined"] for r in g}) > 1 for g in groups.values()),
        "reward_positive": sum(any(r["combined"] > 0 for r in g) for g in groups.values()),
        "no_feasible": sum(not any(r["feasible"] for r in g) for g in groups.values()),
        "full_wrong_contrast": sum(
            any(r["combined"] == 1 for r in g) and any(not r["feasible"] for r in g)
            for g in groups.values()
        ),
        "full": sum(r["combined"] == 1 for g in groups.values() for r in g),
    }


def score_for_revision(rows, math, config):
    from utils.course_06b_v2 import score_rollout as score_v2

    if config.get("post_sft_revision") == "06b_v4":
        from utils.course_06b_v4 import score_online

        return score_online(rows, math)
    scorer = score_rollout if config["course_revision"] == "06b_v3" else score_v2
    return scorer(rows, math)
