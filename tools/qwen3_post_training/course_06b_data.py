"""Train-only worked examples for the single-seed Qwen3-0.6B course.

The model receives an unmodified problem. Solver calls are confined to dataset
construction and independent audits of already generated answers.
"""

from __future__ import annotations

import re
import unicodedata
from hashlib import sha256

from utils.course_protocol import TASKS


def chosen_assignment(resolution, answer):
    return next(
        a["assignment"]["rules"]
        for a in resolution["assignment_query_outputs"]
        if a["query_output"] == answer
    )


ROMAN, GRAVITY, EQUATION = TASKS


def signature(prompt, structure=False):
    text = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", prompt).strip()).casefold()
    if structure:
        text = re.sub(r"\d{2}", "<num>", text)
    return sha256(text.encode()).hexdigest()


def make_record(row, reasoning, answer, variant, **details):
    if row["split"] != "train" or not reasoning.strip():
        raise ValueError("Teachers require worked solutions to Train problems")
    boxed = answer.replace("{", r"\{").replace("}", r"\}")
    completion = reasoning + "\nFinal answer: \\boxed{" + boxed + "}"
    return dict(
        source_id=row["id"],
        source_split="train",
        task_type=row["task_type"],
        prompt=row["prompt"],
        reasoning=reasoning,
        final_answer=answer,
        official_answer=row["answer"],
        completion=completion,
        teacher_variant=variant,
        thinking_enabled=False,
        trace_type="full_trace",
        verification_status="accepted",
        token_length_proxy=len(completion.split()),
        parent_train_id=row.get("parent_train_id"),
        **details,
    )


def generated(task, prompt, answer, parent):
    return dict(
        id="synth-" + signature(prompt)[:24],
        prompt=prompt,
        task_type=task,
        split="train",
        answer=answer,
        parent_train_id=parent["id"],
    )


def equation_teacher(row, math, contrast=False):
    resolution = math["audit_equation_agreement"](row["prompt"])
    valid = resolution["verifier"]
    if not resolution["passed"] or set(valid["query_outputs"]) != {row["answer"]}:
        raise ValueError("Equation SFT requires an unambiguous public solution")
    examples, query = math["_numeric_verifier_parse"](row["prompt"])
    assignment = chosen_assignment(valid, row["answer"])
    rule = assignment[query[2]]
    matches = [(e, a) for e, a in examples if e[2] == query[2]]
    if not matches:
        raise ValueError("Missing demonstration of the query operator")
    lines = [f"Query {query}. Matching examples:"]
    lines.extend(f"{e} = {a}" for e, a in matches)
    if contrast:
        from utils.course_06b_v3 import comparisons

        lines.extend(comparisons(rule, matches, math))
    lines.append(f"Rule: {rule}")
    # Use the same notation and arithmetic for a public check and the query.
    for expr, value in [matches[0], (query, row["answer"])]:
        step = math["sft_next_numeric_witness"](expr, rule)
        if step["output"] != value or math["_numeric_verify_output"](rule, expr) != value:
            raise ValueError("Witness disagrees with public arithmetic")
        lines.append(f"{expr}: {step['arithmetic']} = {step['value']} -> {value}")
    return make_record(
        row,
        "\n".join(lines),
        row["answer"],
        "contrast_v3" if contrast else "match_rule_apply",
        query_rule=rule,
    )


def equation_augmentation(row, rng, math):
    # Only the distribution of operator sets and legal assignments comes from Train.
    # Resample every operand, then prove identifiability from the new text.
    examples, query = math["_numeric_verifier_parse"](row["prompt"])
    resolution = math["audit_equation_agreement"](row["prompt"])["verifier"]
    assign = chosen_assignment(resolution, row["answer"])
    taken = set()

    def redraw(op):
        for _ in range(32):
            expr = f"{rng.randrange(100):02d}{op}{rng.randrange(100):02d}"
            result = math["_numeric_truth_output"](assign[op], expr)
            if result is not None and expr not in taken:
                taken.add(expr)
                return expr, result
        raise ValueError("Cannot render a valid arithmetic example")

    pairs = [redraw(expr[2]) for expr, _ in examples]
    rng.shuffle(pairs)
    q, answer = redraw(query[2])
    body = [row["prompt"].splitlines()[0]] + [f"{e} = {v}" for e, v in pairs]
    prompt = "\n".join(body + [f"Now, determine the result for: {q}"])
    return generated(EQUATION, prompt, answer, row)


def roman_teacher(row, math, official):
    number = official["parse_numeral_prompt"](row["prompt"])[1]
    parts = [int(digit) * 10**power for power, digit in enumerate(str(number)[::-1]) if digit != "0"][
        ::-1
    ]
    pieces = [official["arabic_to_roman"](p) for p in parts]
    if (
        math["solve_numeral_prompt"](row["prompt"])["answer"] != "".join(pieces)
        or "".join(pieces) != row["answer"]
    ):
        raise ValueError("Independent Roman check failed")
    explanation = [f"{number} = {' + '.join(map(str, parts))}"]
    explanation += [f"{p} -> {piece}" for p, piece in zip(parts, pieces)]
    return make_record(row, "\n".join(explanation), row["answer"], "place_value")


def roman_augmentation(parent, rng, official):
    # Transfer place-value rules via three-digit numbers. No held-out query is a target.
    examples, _ = official["parse_numeral_prompt"](parent["prompt"])
    n = rng.randrange(101, 1000)
    prompt = (
        parent["prompt"].rsplit("Now, write the number ", 1)[0]
        + f"Now, write the number {n} in the Wonderland numeral system."
    )
    return generated(ROMAN, prompt, official["arabic_to_roman"](n), parent)


def gravity_augmentation(parent, rng, math):
    examples, _ = math["_gravity_prompt_parts"](parent["prompt"])
    times = rng.sample(range(100, 501), len(examples) + 1)
    g = rng.uniform(4.91, 19.56)
    lines = [parent["prompt"].splitlines()[0]]
    lines += [f"For t = {t / 100:g}s, distance = {0.5 * g * (t / 100) ** 2:.2f} m" for t in times[:-1]]
    lines.append(
        f"Now, determine the falling distance for t = {times[-1] / 100:g}s given d = 0.5*g*t^2."
    )
    prompt = "\n".join(lines)
    return generated(GRAVITY, prompt, math["solve_gravity_prompt"](prompt)["answer"], parent)
