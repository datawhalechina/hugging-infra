"""Visible-answer course v2. Training rewards are separate from the official metric."""

import re
from collections import defaultdict

EQ = "equation_numeric"


def equation_reward(row, math):
    """Partial credit on a completed training answer. No hidden assignment is supplied."""
    if row["task_type"] != EQ or row["source_split"] != "train" or row.get("thinking_enabled", True):
        raise ValueError("Rule rewards require visible Equation training responses")
    return rule_checks(row, math)


def rule_checks(row, math):
    valid = row["finish_reason"] == "stop" and not row["truncated"] and row["predicted"] is not None
    result = {
        "official": bool(valid and row["correct"]),
        "exact": False,
        "feasible": False,
        "executes": False,
        "rule": None,
        "combined": 0.0,
    }
    if not valid:
        return result
    prompt = row["original_prompt"]
    _, query = math["_numeric_verifier_parse"](prompt)
    resolution = math["audit_equation_agreement"](prompt)
    if not resolution["passed"]:
        raise ValueError("Solver and independent verifier disagree")
    names = re.findall(r"^Rule:[ \t]*([^\n]+)$", row["completion"], re.M)
    rule = names[0].strip() if len(names) == 1 else None
    recognized = rule in math["NUMERIC24_RULE_BY_NAME"]
    legal = {a["rules"][query[2]] for a in resolution["verifier"]["valid_assignments"]}
    exact = row["predicted"] == row["expected_answer"]
    feasible = recognized and rule in legal
    executes = recognized and math["_numeric_verify_output"](rule, query) == row["predicted"]
    # Integer tenths avoid non-zero variance from summing nearly equal floats.
    points = 4 * exact + int(result["official"]) + 3 * feasible + 2 * (feasible and executes)
    return {
        "official": result["official"],
        "rule": rule,
        "exact": exact,
        "feasible": feasible,
        "executes": executes,
        "combined": points / 10,
    }


def score_rollout(rows, math):
    groups = defaultdict(list)
    for row in rows:
        row["reward_components"] = equation_reward(row, math)
        groups[row["sample_id"]].append(row["reward_components"]["combined"])
    return {
        "reward_mixed": sum(len(set(g)) > 1 for g in groups.values()),
        "reward_positive": sum(max(g) > 0 for g in groups.values()),
    }


def compact_ols(ref):
    t = ref["trace"]
    return (
        f"S=sum(t^2*d)={t['sum_t_squared_d']:.8g}\nT=sum(t^4)={t['sum_t_fourth']:.8g}\n"
        f"g=2*S/T={t['g_ols']:.8g}\nQuery t={t['query_t']}\nd=g*t^2/2={t['query_raw']:.8g}"
    )


def worked_ols(ref):
    """Supervise contributions and sums, not Python float serialization noise."""
    t = ref["trace"]
    lines = ["Fit d = 0.5*g*t^2 using every observation."]
    for point in t["public_observations"]:
        x, y = point["time"], point["distance"]
        lines.append(f"{x}^2*{y}={point['t_squared_d']:.8g}, {x}^4={point['t_fourth']:.8g}")
    return "\n".join(lines + [compact_ols(ref)])


def check_worked_ols(steps, reference):
    """Recompute each contribution from public values before checking the OLS summary."""
    from math import isclose

    from utils.teaching_gravity import compact_fit

    lines = steps.strip().splitlines()
    if not lines or lines[0] != "Fit d = 0.5*g*t^2 using every observation.":
        return None
    obs = reference["examples"]
    if len(lines) != 1 + len(obs) + 5:
        return "unverifiable", {"missing": "observation or summary"}
    for (t, d), line in zip(obs, lines[1 : 1 + len(obs)], strict=True):
        m = re.fullmatch(r"([\d.]+)\^2\*([\d.]+)=([\d.eE+-]+), ([\d.]+)\^4=([\d.eE+-]+)", line)
        if not m:
            return "unverifiable", {"unparsed": "contribution"}
        try:
            x, y, s, z, u = map(float, m.groups())
        except ValueError:
            return "unverifiable", {"unparsed": "number"}
        if not (
            x == z == float(t)
            and y == float(d)
            and isclose(s, x * x * y, rel_tol=1e-6)
            and isclose(u, x**4, rel_tol=1e-6)
        ):
            return "contradictory", {"incorrect": "contribution"}
    return compact_fit("\n".join(lines[-5:]), reference)


def gravity_ready(metrics, config):
    g = metrics["gravity"]
    expected = config["panels"]["tune"]["gravity"] + config["tune_extra"]["gravity"]
    return g["n"] == expected and g["correct"] / expected >= config["targets"]["gravity_floor"]


def practical_key(method, metrics, parent, config):
    if method == "sft":
        if not gravity_ready(metrics, config):
            return None
        q = metrics[EQ]
        return (q["correct"], q["rule_consistent"], metrics["gravity"]["correct"], -q["truncated"])
    if method == "dpo":
        g = metrics["gravity"]
        if g["correct"] < parent["gravity"]["correct"]:
            return None
        return (-g["mean_output_tokens"], g["correct"])
    q = metrics[EQ]
    return (q["correct"], q["rule_consistent"], -q["truncated"])


def critic_summary(values, returns):
    """Aggregate across the entire rollout, since each single return vector is constant."""
    import torch

    y = torch.cat(returns).float()
    v = torch.cat(values).float()
    diff = y - v
    var = y.var(unbiased=False)
    return {
        "tokens": y.numel(),
        "mse": float(diff.square().mean()),
        "explained_variance": float(1 - diff.var(unbiased=False) / var) if var > 1e-8 else None,
        "advantage_std": float(diff.std(unbiased=False)),
        "advantage_rms": float(diff.square().mean().sqrt()),
    }


def dev_quality(metrics, rows):
    """Tie-break Equation checkpoints using the same public rule and answer checks."""
    from utils import solvers

    math = vars(solvers)
    checks = []
    for row in rows:
        if row["task_type"] == EQ:
            checks.append(rule_checks(row, math))
    if len(checks) != metrics[EQ]["n"]:
        raise ValueError("Incomplete Equation development data")
    metrics[EQ]["rule_consistent"] = sum(c["exact"] and c["feasible"] and c["executes"] for c in checks)
