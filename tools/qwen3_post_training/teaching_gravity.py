"""All-observation Gravity exercises and numerical proof checks for the teaching runs."""

import re
from math import fsum, isclose, isfinite

FIT_INSTRUCTION = (
    "Use every observation to fit d = 0.5*g*t^2 by least squares through the origin. "
    "Show the two sums, the fitted g, the query time and the unrounded query distance. "
    "Round only the final distance to two decimal places."
)
NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[-+]?\d+)?"
BOX = re.compile(
    r"(?:(?:final\s+answer\s*:|(?:the\s+)?(?:falling\s+)?distance\s+is)\s*)?"
    r"\$?\\boxed\{\s*(" + NUMBER + r")\s*\}\$?(?:\s*(?:m|met(?:er|re)s?))?\.?",
    re.I,
)


def fit_prompt(prompt):
    return prompt if prompt.endswith(FIT_INSTRUCTION) else prompt + "\n\n" + FIT_INSTRUCTION


def compact_fit(thinking, reference):
    """Certify labelled sufficient statistics in flexible order with independent public values."""
    obs = [(float(t), float(d)) for t, d in reference["examples"]]
    expected = {
        "S": fsum(t * t * d for t, d in obs),
        "T": fsum(t**4 for t, _ in obs),
        "g": reference["g_ols"],
        "query_t": float(reference["query_t"]),
        "distance": reference["query_raw"],
    }
    values, aliases, relations, unknown = {}, {}, {}, []
    for line in re.split(r"[\n;]+", thinking):
        line = line.strip().strip("$").rstrip(".").strip()
        if not line:
            continue
        # Discard only non-mathematical framing. Extra numerical claims require verification.
        if re.fullmatch(
            r"(?:using|use|fit(?:ting)?(?: with)?|from|based on) (?:all|every|the) "
            r"(?:public |given )?(?:observations?|data points?|samples?)"
            r"(?: (?:for|in) (?:the )?(?:least.squares|ols) fit)?[.:]?",
            line,
            re.I,
        ):
            continue
        text = (
            line.lower()
            .replace(r"\cdot", "*")
            .replace(r"\times", "*")
            .replace("·", "*")
            .replace("×", "*")
            .replace("²", "^2")
            .replace("⁴", "^4")
            .replace("**", "^")
            .replace(r"\sum", "sum")
            .replace("Σ", "sum")
            .replace("σ", "sum")
            .replace("_{i}", "")
            .replace("_i", "")
            .replace("^{2}", "^2")
            .replace("^{4}", "^4")
            .replace(r"\(", "")
            .replace(r"\)", "")
            .replace(r"\,", "")
        )
        text = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"\1/\2", "".join(text.split()))
        fields = re.split(r"\s*=\s*", text)
        if len(fields) < 2 or not re.fullmatch(NUMBER, fields[-1]):
            unknown.append(line)
            continue
        lhs = fields[:-1]
        formula = lhs[-1]
        if formula in ("sum(t^2*d)", "sum(d*t^2)", "sum(t^2d)", "sumt^2d", "sumt^2*d"):
            field = "S"
        elif formula in ("sum(t^4)", "sumt^4"):
            field = "T"
        elif len(lhs) == 1 and formula in ("queryt", "querytime", "tq", "t_q", "tquery"):
            field = "query_t"
        elif len(lhs) == 2 and lhs[0] in ("g", "fittedg"):
            field = "g"
            relations[field] = formula
        elif len(lhs) == 2 and lhs[0] in ("d", "distance", "dq", "d_q"):
            field = "distance"
            relations[field] = formula
        else:
            unknown.append(line)
            continue
        if field in values:
            return "unverifiable", {"duplicate": field}
        if field in ("S", "T") and len(lhs) > 1:
            if len(lhs) != 2 or not re.fullmatch("[a-z]+", lhs[0]) or lhs[0] in aliases.values():
                return "unverifiable", {"sum_label": line}
            aliases[field] = lhs[0]
        values[field] = float(fields[-1])
    errors = [
        k
        for k, v in values.items()
        if not isfinite(v) or not isclose(v, expected[k], rel_tol=1e-4, abs_tol=1e-5)
    ]
    if errors:
        return "contradictory", {"incorrect": errors}
    if unknown or values.keys() != expected.keys():
        return "unverifiable", {
            "missing": sorted(expected.keys() - values.keys()),
            "unparsed_lines": len(unknown),
        }
    num, den = aliases.get("S", "s"), aliases.get("T", "t")
    if num == den or {num, den} & {"g", "d"}:
        return "unverifiable", {"ambiguous_sum_labels": [num, den]}
    if relations["g"] == f"{num}/{den}":
        return "contradictory", {"incorrect": ["g_relation"]}
    if relations["g"] not in (f"2*{num}/{den}", f"2{num}/{den}", f"{num}*2/{den}", f"2*({num}/{den})"):
        return "unverifiable", {"relation": "g"}
    if relations["distance"] not in ("0.5*g*t^2", "g*t^2/2", "g/2*t^2", "t^2*g/2", "0.5*t^2*g"):
        return "unverifiable", {"relation": "distance"}
    return "verified", {"fields": list(expected)}


def gravity_process(row, proof):
    if row["finish_reason"] != "stop" or row.get("truncated"):
        return dict(status="unverifiable", version="ols", reasons=["incomplete"])
    if row.get("thinking_enabled", True):
        try:
            thinking, final = proof["gravity_c3_split_channels"](row["completion"])
        except ValueError as exc:
            return dict(status="unverifiable", version="ols", reasons=[str(exc)])
    else:
        # The visible course uses one line for the answer following the worked steps.
        thinking, _, final = row["completion"].strip().rpartition("\n")
        if (
            not thinking
            or not BOX.fullmatch(final.strip())
            or "<think>" in thinking
            or "</think>" in thinking
        ):
            return dict(status="unverifiable", version="ols", reasons=["missing_visible_proof_or_box"])
    ref = proof["gravity_nl_public_reference"](row["prompt"])
    if thinking.startswith(("Fit every observation.", "t²d t⁴")):
        from utils.course_06b_v3 import SHORT, gravity_check

        status, detail = gravity_check(thinking, ref)
        box = BOX.fullmatch(final.strip())
        if status == "verified" and (
            not box or not row["correct"] or float(box[1]) != float(ref["answer"])
        ):
            status, detail = "contradictory", {"incorrect": "final"}
        style = "compact_running_v3" if thinking.startswith(SHORT) else "worked_running_v3"
        return dict(
            status=status,
            version=style,
            checks=detail,
            reasons=[] if status == "verified" else list(detail),
        )
    if thinking.startswith("Fit d = 0.5*g*t^2 using every observation."):
        from utils.course_06b_v2 import check_worked_ols

        status, detail = check_worked_ols(thinking, ref)
        box = BOX.fullmatch(final.strip())
        if status == "verified" and (
            not box or not row["correct"] or float(box[1]) != float(ref["answer"])
        ):
            status, detail = "contradictory", {"incorrect": "final"}
        return dict(
            status=status,
            version="worked_ols_v2",
            checks=detail,
            reasons=[] if status == "verified" else list(detail),
        )
    status, detail = compact_fit(thinking, ref)
    final_match = BOX.fullmatch(final.strip())
    if status == "verified":
        if not final_match:
            status, detail = "unverifiable", {"final": "missing_single_box"}
        elif float(final_match[1]) != float(ref["answer"]) or not row["correct"]:
            status, detail = "contradictory", {"final": "incorrect"}
        return dict(
            status=status,
            version="compact_ols",
            reasons=[] if status == "verified" else list(detail),
            checks=detail,
        )
    if status == "contradictory":
        return dict(status=status, version="compact_ols", reasons=list(detail), checks=detail)
    return dict(status="unverifiable", version="unknown", reasons=["unknown_format"])
