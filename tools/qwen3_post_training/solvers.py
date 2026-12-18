"""Public mathematical solvers and independent verifiers for the three course tasks."""

from __future__ import annotations

import json
import re

import numpy as np

ROMAN_GRAMMAR = re.compile(r"M{0,3}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})")

ROMAN_VALUES = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}


def canonical_roman_to_int(roman):
    if not isinstance(roman, str) or not roman or not ROMAN_GRAMMAR.fullmatch(roman):
        raise ValueError("非规范罗马数字")
    values = [ROMAN_VALUES[char] for char in roman]
    result = sum(
        -value if index + 1 < len(values) and value < values[index + 1] else value
        for index, value in enumerate(values)
    )
    if not 1 <= result <= 3999:
        raise ValueError("超出标准范围")
    return result


def verify_roman_number(number, roman):
    if not re.fullmatch(r"[0-9]+", str(number)):
        return False
    try:
        return canonical_roman_to_int(roman) == int(number)
    except (TypeError, ValueError, KeyError):
        return False


def parse_numeral_prompt(prompt):
    pairs = [(int(a), b) for a, b in re.findall(r"(?m)^(\d+)\s*->\s*([A-Z]+)\s*$", prompt)]
    mapping_lines = [line for line in prompt.splitlines() if "->" in line]
    query = re.search(r"Now, write the number (\d+) in the Wonderland numeral system\.\s*$", prompt)
    if not query or not pairs or len(mapping_lines) != len(pairs):
        raise ValueError("Numeral 题面解析失败")
    return pairs, int(query.group(1))


def solve_numeral_prompt(prompt):
    examples, query = parse_numeral_prompt(prompt)
    if not all(verify_roman_number(number, roman) for number, roman in examples):
        raise ValueError("示例不满足公开标准 Roman 先验")
    remaining, components = query, []
    # Solver uses greedy subtraction; example encoder uses place-value tables.
    for value, token in (
        (1000, "M"),
        (900, "CM"),
        (500, "D"),
        (400, "CD"),
        (100, "C"),
        (90, "XC"),
        (50, "L"),
        (40, "XL"),
        (10, "X"),
        (9, "IX"),
        (5, "V"),
        (4, "IV"),
        (1, "I"),
    ):
        while remaining >= value:
            components.append({"arabic": value, "roman": token})
            remaining -= value
    return {
        "status": "solved",
        "answer": "".join(part["roman"] for part in components),
        "trace": {"query_number": query, "components": components},
    }


NUMERIC24_RULES = [
    {
        "name": "sub",
        "parse": "AB_CD",
        "operation": "sub_lr",
        "format": "raw",
        "family": "normal",
        "group": "sub_or_mod_like",
    },
    {
        "name": "absdiff",
        "parse": "AB_CD",
        "operation": "abs_sub",
        "format": "raw",
        "family": "normal",
        "group": "sub_or_mod_like",
    },
    {
        "name": "absdiff_prefix",
        "parse": "AB_CD",
        "operation": "abs_sub",
        "format": "sign_prefix_raw",
        "family": "normal",
        "group": "sub_or_mod_like",
    },
    {
        "name": "join",
        "parse": "AB_CD",
        "operation": "concat_lr",
        "format": "raw",
        "family": "join",
        "group": "join_like",
    },
    {
        "name": "join_swap",
        "parse": "AB_CD",
        "operation": "concat_rl",
        "format": "raw",
        "family": "join",
        "group": "join_like",
    },
    {
        "name": "add",
        "parse": "AB_CD",
        "operation": "add",
        "format": "raw",
        "family": "normal",
        "group": "add_like",
    },
    {
        "name": "add_p1",
        "parse": "AB_CD",
        "operation": "add_p1",
        "format": "raw",
        "family": "normal",
        "group": "add_like",
    },
    {
        "name": "add_m1",
        "parse": "AB_CD",
        "operation": "add_m1",
        "format": "raw",
        "family": "normal",
        "group": "add_like",
    },
    {
        "name": "mul",
        "parse": "AB_CD",
        "operation": "mul",
        "format": "raw",
        "family": "normal",
        "group": "mul_like",
    },
    {
        "name": "mul_p1",
        "parse": "AB_CD",
        "operation": "mul_p1",
        "format": "raw",
        "family": "normal",
        "group": "mul_like",
    },
    {
        "name": "mul_m1",
        "parse": "AB_CD",
        "operation": "mul_m1",
        "format": "raw",
        "family": "normal",
        "group": "mul_like",
    },
    {
        "name": "maxmodmin",
        "parse": "AB_CD",
        "operation": "max_mod_min",
        "format": "raw",
        "family": "normal",
        "group": "sub_or_mod_like",
    },
    {
        "name": "flip_add",
        "parse": "BA_DC",
        "operation": "add",
        "format": "rev",
        "family": "flip",
        "group": "add_like",
    },
    {
        "name": "flip_add_p1",
        "parse": "BA_DC",
        "operation": "add_p1",
        "format": "rev",
        "family": "flip",
        "group": "add_like",
    },
    {
        "name": "flip_add_m1",
        "parse": "BA_DC",
        "operation": "add_m1",
        "format": "rev",
        "family": "flip",
        "group": "add_like",
    },
    {
        "name": "flip_mul",
        "parse": "BA_DC",
        "operation": "mul",
        "format": "rev",
        "family": "flip",
        "group": "mul_like",
    },
    {
        "name": "flip_mul_p1",
        "parse": "BA_DC",
        "operation": "mul_p1",
        "format": "rev",
        "family": "flip",
        "group": "mul_like",
    },
    {
        "name": "flip_mul_m1",
        "parse": "BA_DC",
        "operation": "mul_m1",
        "format": "rev",
        "family": "flip",
        "group": "mul_like",
    },
    {
        "name": "flip_absdiff",
        "parse": "BA_DC",
        "operation": "abs_sub",
        "format": "rev",
        "family": "flip",
        "group": "sub_or_mod_like",
    },
    {
        "name": "flip_maxmodmin",
        "parse": "BA_DC",
        "operation": "max_mod_min",
        "format": "rev",
        "family": "flip",
        "group": "sub_or_mod_like",
    },
    {
        "name": "flip_sub_prefix",
        "parse": "BA_DC",
        "operation": "sub_lr",
        "format": "sign_prefix_rev",
        "family": "flip",
        "group": "sub_or_mod_like",
    },
    {
        "name": "flip_sub_suffix",
        "parse": "BA_DC",
        "operation": "sub_rl",
        "format": "rev_or_neg_suffix",
        "family": "flip",
        "group": "sub_or_mod_like",
    },
    {
        "name": "flip_absdiff_prefix",
        "parse": "BA_DC",
        "operation": "abs_sub",
        "format": "always_prefix_rev",
        "family": "flip",
        "group": "sub_or_mod_like",
    },
    {
        "name": "flip_absdiff_suffix",
        "parse": "BA_DC",
        "operation": "abs_sub",
        "format": "always_suffix_rev",
        "family": "flip",
        "group": "sub_or_mod_like",
    },
]

NUMERIC24_RULE_BY_NAME = {rule["name"]: rule for rule in NUMERIC24_RULES}


def _gravity_prompt_parts(prompt: str) -> tuple[list[tuple[str, str]], str | None]:
    examples = [
        (t, d)
        for t, d in re.findall(
            r"For t = ([-+]?\d+(?:\.\d+)?)s, distance = ([-+]?\d+(?:\.\d+)?) m", str(prompt)
        )
    ]
    query_match = re.search(r"falling distance for t = ([-+]?\d+(?:\.\d+)?)s", str(prompt))
    return examples, query_match.group(1) if query_match else None


def solve_gravity_prompt(prompt: str) -> dict[str, object]:
    """Solver: infer g from the public examples using OLS, then answer the query."""
    examples, query_t = _gravity_prompt_parts(prompt)
    if len(examples) < 2 or query_t is None:
        return {"status": "invalid_prompt", "answer": None, "inferred_g": None, "trace": {}}
    times = np.asarray([float(t) for t, _ in examples], dtype=float)
    distances = np.asarray([float(d) for _, d in examples], dtype=float)
    denominator = float(np.sum(np.power(times, 4)))
    if denominator <= 0:
        return {"status": "invalid_prompt", "answer": None, "inferred_g": None, "trace": {}}
    g_ols = 2.0 * float(np.sum(np.square(times) * distances)) / denominator
    query_raw = 0.5 * g_ols * float(query_t) ** 2
    answer = f"{query_raw:.2f}"
    trace = {
        "solver": "ols_from_public_examples",
        "g_estimates": [2.0 * d / (t * t) for t, d in zip(times.tolist(), distances.tolist())],
        "g_ols": g_ols,
        "query_t": str(query_t),
        "query_raw": query_raw,
    }
    return {"status": "solved", "answer": answer, "inferred_g": g_ols, "trace": trace}


def _gravity_verifier_fit(examples: list[tuple[str, str]]) -> dict[str, object]:
    """Independent verifier-side parameter fit; no generator or Solver call."""
    try:
        times = np.asarray([float(t) for t, _ in examples], dtype=float)
        distances = np.asarray([float(d) for _, d in examples], dtype=float)
    except (TypeError, ValueError):
        return {"valid": False, "g_ols": None, "g_median": None, "residuals": []}
    if len(times) < 2 or np.any(times <= 0) or not np.all(np.isfinite(distances)):
        return {"valid": False, "g_ols": None, "g_median": None, "residuals": []}
    denominator = float(np.sum(np.power(times, 4)))
    if denominator <= 0:
        return {"valid": False, "g_ols": None, "g_median": None, "residuals": []}
    per_example = 2.0 * distances / np.square(times)
    g_ols = 2.0 * float(np.sum(np.square(times) * distances)) / denominator
    g_median = float(np.median(per_example))
    residuals = (distances - 0.5 * g_ols * np.square(times)).tolist()
    return {
        "valid": True,
        "g_ols": g_ols,
        "g_median": g_median,
        "g_estimates": per_example.tolist(),
        "residuals": residuals,
        "times": times.tolist(),
        "distances": distances.tolist(),
    }


NUMERIC_EXPRESSION_RE = re.compile(r"^\d{2}[^\d]\d{2}$")


def _numeric_operands(expression: str, parse_name: str) -> tuple[str, str]:
    if NUMERIC_EXPRESSION_RE.fullmatch(expression) is None:
        raise ValueError("invalid_numeric_expression")
    left_text, right_text = expression[:2], expression[3:]
    if parse_name == "AB_CD":
        return left_text, right_text
    if parse_name == "BA_DC":
        return left_text[::-1], right_text[::-1]
    raise ValueError("unsupported_parse")


def _numeric_operation(operation: str, left_text: str, right_text: str) -> int | str | None:
    left, right = int(left_text), int(right_text)
    if operation == "concat_lr":
        return left_text + right_text
    if operation == "concat_rl":
        return right_text + left_text
    if operation == "add":
        return left + right
    if operation == "add_p1":
        return left + right + 1
    if operation == "add_m1":
        return left + right - 1
    if operation == "sub_lr":
        return left - right
    if operation == "sub_rl":
        return right - left
    if operation == "abs_sub":
        return abs(left - right)
    if operation == "mul":
        return left * right
    if operation == "mul_p1":
        return left * right + 1
    if operation == "mul_m1":
        return left * right - 1
    if operation == "max_mod_min":
        smaller = min(left, right)
        return None if smaller == 0 else max(left, right) % smaller
    raise ValueError(f"unsupported_operation:{operation}")


def _numeric_sign_token(operator: str) -> str:
    return "-" if operator == "-" else operator


def _numeric_format(value: int | str, format_name: str, operator: str) -> str | None:
    if format_name == "raw":
        if isinstance(value, str):
            return value
        return str(value) if value >= 0 else f"{_numeric_sign_token(operator)}{abs(value)}"
    if not isinstance(value, int):
        return None
    if format_name == "rev":
        return str(value)[::-1] if value >= 0 else None
    if format_name == "sign_prefix_rev":
        return (
            str(value)[::-1] if value >= 0 else f"{_numeric_sign_token(operator)}{str(abs(value))[::-1]}"
        )
    if format_name == "zpad2":
        return f"{_numeric_sign_token(operator)}{abs(value):02d}" if value < 0 else f"{value:02d}"
    if format_name == "neg_prefix_rev":
        return (
            "0"
            if value == 0
            else (None if value > 0 else f"{_numeric_sign_token(operator)}{str(abs(value))[::-1]}")
        )
    if format_name == "always_prefix_rev":
        return "0" if value == 0 else f"{_numeric_sign_token(operator)}{str(abs(value))[::-1]}"
    if format_name == "sign_prefix_raw":
        return "0" if value == 0 else f"{operator}{abs(value)}"
    if format_name == "sign_prefix_zpad2":
        return "00" if value == 0 else f"{operator}{abs(value):02d}"
    if format_name == "neg_suffix_rev":
        return "0" if value == 0 else f"{str(abs(value))[::-1]}{operator}"
    if format_name == "always_suffix_rev":
        return "0" if value == 0 else f"{str(abs(value))[::-1]}{operator}"
    if format_name == "rev_or_neg_suffix":
        return str(value)[::-1] if value >= 0 else f"{str(abs(value))[::-1]}{operator}"
    raise ValueError(f"unsupported_format:{format_name}")


def numeric_rule_output(rule_name: str, expression: str) -> str | None:
    spec = NUMERIC24_RULE_BY_NAME[rule_name]
    left_text, right_text = _numeric_operands(expression, spec["parse"])
    operation_value = _numeric_operation(spec["operation"], left_text, right_text)
    return (
        None
        if operation_value is None
        else _numeric_format(operation_value, spec["format"], expression[2])
    )


def _parse_numeric_prompt(prompt: str) -> tuple[list[tuple[str, str]], str] | None:
    examples, query = [], None
    for line in str(prompt).splitlines():
        line = line.strip()
        if line.startswith("Now, determine the result for:"):
            query = line.split(":", 1)[1].strip()
        elif " = " in line:
            expression, output = line.split(" = ", 1)
            if NUMERIC_EXPRESSION_RE.fullmatch(expression.strip()):
                examples.append((expression.strip(), output.strip()))
    return (examples, query) if examples and query and NUMERIC_EXPRESSION_RE.fullmatch(query) else None


def _numeric_candidate_rules(examples: list[tuple[str, str]], operator: str) -> list[str]:
    same_operator = [
        (expression, output) for expression, output in examples if expression[2] == operator
    ]
    candidates = []
    for rule in NUMERIC24_RULES:
        if all(
            numeric_rule_output(rule["name"], expression) == output
            for expression, output in same_operator
        ):
            candidates.append(rule["name"])
    return candidates


def _numeric_valid_assignments(
    candidates_by_operator: dict[str, list[str]], operators: list[str]
) -> list[dict[str, str]]:
    assignments = []
    for mode in ("normal", "flip"):
        selected = {}
        used_groups = set()

        def backtrack(index: int) -> None:
            if index == len(operators):
                assignment = {"mode": mode, "rules": dict(selected)}
                if not any(a["rules"] == assignment["rules"] for a in assignments):
                    assignments.append(assignment)
                return
            operator = operators[index]
            for rule_name in candidates_by_operator[operator]:
                spec = NUMERIC24_RULE_BY_NAME[rule_name]
                if spec["family"] != "join" and spec["family"] != mode:
                    continue
                group = spec["group"]
                if group != "join_like" and group in used_groups:
                    continue
                selected[operator] = rule_name
                if group != "join_like":
                    used_groups.add(group)
                backtrack(index + 1)
                if group != "join_like":
                    used_groups.remove(group)
                selected.pop(operator, None)

        backtrack(0)
    return assignments


def solve_equation_numeric_prompt(prompt: str) -> dict[str, object]:
    parsed = _parse_numeric_prompt(prompt)
    if parsed is None:
        return {"status": "invalid_prompt", "query_outputs": []}
    examples, query_expression = parsed
    query_operator = query_expression[2]
    example_operators = []
    for expression, _ in examples:
        if expression[2] not in example_operators:
            example_operators.append(expression[2])
    operators = example_operators + ([] if query_operator in example_operators else [query_operator])
    candidates_by_operator = {
        operator: _numeric_candidate_rules(examples, operator) for operator in operators
    }
    if any(not values for values in candidates_by_operator.values()):
        return {
            "status": "no_compatible_rule",
            "query_outputs": [],
            "candidates_by_operator": candidates_by_operator,
        }
    assignments = _numeric_valid_assignments(candidates_by_operator, operators)
    # An undefined Query operation is not a legal computable assignment.
    undefined = sum(
        numeric_rule_output(a["rules"][query_operator], query_expression) is None for a in assignments
    )
    assignments = [
        a
        for a in assignments
        if numeric_rule_output(a["rules"][query_operator], query_expression) is not None
    ]
    query_outputs = sorted(
        {numeric_rule_output(a["rules"][query_operator], query_expression) for a in assignments}
    )
    answer_unique = bool(assignments) and len(query_outputs) == 1
    return {
        "status": "solved" if assignments else "no_valid_global_assignment",
        "query_operator": query_operator,
        "query_operator_in_examples": query_operator in example_operators,
        "candidates_by_operator": candidates_by_operator,
        "valid_assignment_count": len(assignments),
        "valid_assignments": assignments,
        "assignment_query_outputs": [
            {
                "assignment": a,
                "query_output": numeric_rule_output(a["rules"][query_operator], query_expression),
            }
            for a in assignments
        ],
        "undefined_query_assignments": undefined,
        "query_outputs": query_outputs,
        "answer_unique": answer_unique,
        "rule_assignment_unique": len(assignments) == 1,
        # A witness is illustrative; uniqueness is established over ALL assignments.
        "selected_assignment": assignments[0] if answer_unique else None,
    }


def _numeric_truth_output(rule_name: str, expression: str) -> str | None:
    """Generator-side arithmetic implementation kept separate from the solver API."""
    spec = NUMERIC24_RULE_BY_NAME[rule_name]
    left, right = expression[:2], expression[3:]
    if spec["parse"] == "BA_DC":
        left, right = left[::-1], right[::-1]
    a, b = int(left), int(right)
    operation = spec["operation"]
    if operation == "concat_lr":
        value = left + right
    elif operation == "concat_rl":
        value = right + left
    elif operation == "add":
        value = a + b
    elif operation == "add_p1":
        value = a + b + 1
    elif operation == "add_m1":
        value = a + b - 1
    elif operation == "sub_lr":
        value = a - b
    elif operation == "sub_rl":
        value = b - a
    elif operation == "abs_sub":
        value = abs(a - b)
    elif operation == "mul":
        value = a * b
    elif operation == "mul_p1":
        value = a * b + 1
    elif operation == "mul_m1":
        value = a * b - 1
    elif operation == "max_mod_min":
        value = None if min(a, b) == 0 else max(a, b) % min(a, b)
    else:
        raise ValueError(operation)
    return None if value is None else _numeric_format(value, spec["format"], expression[2])


def _numeric_verifier_format(value: int | str, format_name: str, operator: str) -> str | None:
    """Verifier-only formatter; kept separate from generator and Solver formatters."""
    if format_name == "raw":
        if isinstance(value, str):
            return value
        return str(value) if value >= 0 else f"{operator}{abs(value)}"
    if not isinstance(value, int):
        return None
    if format_name == "rev":
        return str(value)[::-1] if value >= 0 else None
    if format_name == "sign_prefix_rev":
        return str(value)[::-1] if value >= 0 else f"{operator}{str(abs(value))[::-1]}"
    if format_name == "zpad2":
        return f"{operator}{abs(value):02d}" if value < 0 else f"{value:02d}"
    if format_name == "neg_prefix_rev":
        return "0" if value == 0 else (None if value > 0 else f"{operator}{str(abs(value))[::-1]}")
    if format_name == "always_prefix_rev":
        return "0" if value == 0 else f"{operator}{str(abs(value))[::-1]}"
    if format_name == "sign_prefix_raw":
        return "0" if value == 0 else f"{operator}{abs(value)}"
    if format_name == "sign_prefix_zpad2":
        return "00" if value == 0 else f"{operator}{abs(value):02d}"
    if format_name == "neg_suffix_rev":
        return "0" if value == 0 else f"{str(abs(value))[::-1]}{operator}"
    if format_name == "always_suffix_rev":
        return "0" if value == 0 else f"{str(abs(value))[::-1]}{operator}"
    if format_name == "rev_or_neg_suffix":
        return str(value)[::-1] if value >= 0 else f"{str(abs(value))[::-1]}{operator}"
    raise ValueError(f"unsupported_format:{format_name}")


def _numeric_verify_output(rule_name: str, expression: str) -> str | None:
    """Verifier-side arithmetic and formatting implementation."""
    spec = NUMERIC24_RULE_BY_NAME.get(rule_name)
    if spec is None or NUMERIC_EXPRESSION_RE.fullmatch(expression) is None:
        return None
    left_text, right_text = expression[:2], expression[3:]
    if spec["parse"] == "BA_DC":
        left_text, right_text = left_text[::-1], right_text[::-1]
    left, right = int(left_text), int(right_text)
    op = spec["operation"]
    if op == "concat_lr":
        value = left_text + right_text
    elif op == "concat_rl":
        value = right_text + left_text
    elif op == "add":
        value = left + right
    elif op == "add_p1":
        value = left + right + 1
    elif op == "add_m1":
        value = left + right - 1
    elif op == "sub_lr":
        value = left - right
    elif op == "sub_rl":
        value = right - left
    elif op == "abs_sub":
        value = abs(left - right)
    elif op == "mul":
        value = left * right
    elif op == "mul_p1":
        value = left * right + 1
    elif op == "mul_m1":
        value = left * right - 1
    elif op == "max_mod_min":
        value = None if min(left, right) == 0 else max(left, right) % min(left, right)
    else:
        return None
    return None if value is None else _numeric_verifier_format(value, spec["format"], expression[2])


def _numeric_verifier_candidate_rules(examples: list[tuple[str, str]], operator: str) -> list[str]:
    same_operator = [
        (expression, output) for expression, output in examples if expression[2] == operator
    ]
    candidates = []
    for rule in NUMERIC24_RULES:
        if all(
            _numeric_verify_output(rule["name"], expression) == output
            for expression, output in same_operator
        ):
            candidates.append(rule["name"])
    return candidates


def _numeric_verifier_parse(prompt):
    """Independent parser: do not reuse the Solver parser."""
    examples, queries = [], []
    for raw in str(prompt).splitlines():
        line = raw.strip()
        if line.startswith("Now, determine the result for:"):
            queries.append(line[len("Now, determine the result for:") :].strip())
        elif " = " in line:
            parts = line.split(" = ", 1)
            if re.fullmatch(r"[0-9]{2}[^0-9\s][0-9]{2}", parts[0]):
                examples.append((parts[0], parts[1].strip()))
    if (
        len(queries) != 1
        or not examples
        or re.fullmatch(r"[0-9]{2}[^0-9\s][0-9]{2}", queries[0]) is None
    ):
        return None
    return examples, queries[0]


def _numeric_verifier_valid_assignments(candidates_by_operator, operators):
    """Independent Cartesian enumeration and constraint filtering."""
    from itertools import product

    assignments, seen = [], set()
    if len(set(operators)) != len(operators):
        return []
    for chosen in product(*(candidates_by_operator.get(op, []) for op in operators)):
        if any(name not in NUMERIC24_RULE_BY_NAME for name in chosen):
            continue
        specs = [NUMERIC24_RULE_BY_NAME[name] for name in chosen]
        families = {r["family"] for r in specs if r["family"] != "join"}
        groups = [r["group"] for r in specs if r["group"] != "join_like"]
        if len(families) > 1 or len(groups) != len(set(groups)):
            continue
        key = tuple(zip(operators, chosen))
        if key in seen:
            continue
        seen.add(key)
        assignments.append({"mode": next(iter(families)) if families else "normal", "rules": dict(key)})
    return assignments


def verify_equation_numeric_prompt(prompt: str) -> dict[str, object]:
    """Independent Verifier path; does not call solve_equation_numeric_prompt."""
    parsed = _numeric_verifier_parse(prompt)
    if parsed is None:
        return {"status": "invalid_prompt", "query_outputs": [], "valid_assignment_count": 0}
    examples, query_expression = parsed
    query_operator = query_expression[2]
    example_operators = []
    for expression, _ in examples:
        if expression[2] not in example_operators:
            example_operators.append(expression[2])
    operators = example_operators + ([] if query_operator in example_operators else [query_operator])
    candidates_by_operator = {
        operator: _numeric_verifier_candidate_rules(examples, operator) for operator in operators
    }
    if any(not values for values in candidates_by_operator.values()):
        return {
            "status": "no_compatible_rule",
            "query_outputs": [],
            "candidates_by_operator": candidates_by_operator,
            "valid_assignment_count": 0,
        }
    assignments = _numeric_verifier_valid_assignments(candidates_by_operator, operators)
    undefined = sum(
        _numeric_verify_output(a["rules"][query_operator], query_expression) is None for a in assignments
    )
    assignments = [
        a
        for a in assignments
        if _numeric_verify_output(a["rules"][query_operator], query_expression) is not None
    ]
    query_outputs = sorted(
        {_numeric_verify_output(a["rules"][query_operator], query_expression) for a in assignments}
    )
    return {
        "status": "solved" if assignments else "no_valid_global_assignment",
        "query_operator": query_operator,
        "query_operator_in_examples": query_operator in example_operators,
        "candidates_by_operator": candidates_by_operator,
        "valid_assignment_count": len(assignments),
        "valid_assignments": assignments,
        "assignment_query_outputs": [
            {
                "assignment": a,
                "query_output": _numeric_verify_output(a["rules"][query_operator], query_expression),
            }
            for a in assignments
        ],
        "undefined_query_assignments": undefined,
        "query_outputs": query_outputs,
        "answer_unique": bool(assignments) and len(query_outputs) == 1,
        "rule_assignment_unique": len(assignments) == 1,
        "selected_assignment": assignments[0] if assignments and len(query_outputs) == 1 else None,
    }


def _equation_assignment_set(assignments):
    # Set equality includes complete rule maps, not just the number of maps.
    return {json.dumps(a, sort_keys=True, ensure_ascii=False) for a in assignments}


def audit_equation_agreement(prompt):
    solver, verifier = solve_equation_numeric_prompt(prompt), verify_equation_numeric_prompt(prompt)
    checks = {
        "status": solver.get("status") == verifier.get("status"),
        "candidate_sets": {op: set(rs) for op, rs in solver.get("candidates_by_operator", {}).items()}
        == {op: set(rs) for op, rs in verifier.get("candidates_by_operator", {}).items()},
        "assignment_sets": _equation_assignment_set(solver.get("valid_assignments", []))
        == _equation_assignment_set(verifier.get("valid_assignments", [])),
        "query_outputs": solver.get("query_outputs") == verifier.get("query_outputs"),
        "answer_unique": solver.get("answer_unique", False) == verifier.get("answer_unique", False),
    }
    return {"passed": all(checks.values()), "checks": checks, "solver": solver, "verifier": verifier}


def gravity_nl_public_reference(prompt):
    """Independent public-only OLS. Neither Solver nor its parser is called."""
    import math
    import re

    number = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)"
    pairs = re.findall(
        r"For\s+t\s*=\s*(" + number + r")s,\s*distance\s*=\s*(" + number + r")\s*m", prompt
    )
    query = re.search(
        r"(?:determine|calculate)\s+the\s+falling\s+distance\s+for\s+t\s*=\s*(" + number + r")s",
        prompt,
        re.I,
    )
    if len(pairs) < 2 or not query:
        raise ValueError("Unparseable public Gravity prompt")
    values = [(float(t), float(d)) for t, d in pairs]
    if any(t <= 0 or d < 0 or not math.isfinite(t + d) for t, d in values):
        raise ValueError("Invalid public Gravity example")
    denominator = math.fsum(t**4 for t, _ in values)
    fitted = 2 * math.fsum(t * t * d for t, d in values) / denominator
    t = float(query.group(1))
    raw = fitted * t * t / 2
    return {
        "examples": pairs,
        "g_ols": fitted,
        "query_t": query.group(1),
        "query_raw": raw,
        "answer": f"{raw:.2f}",
        "method": "independent_fsum_ols_all_public_examples",
    }


def gravity_c2_solver_reference(prompt):
    """Public-only rich reference; the existing Solver and independent fit are reused."""
    import math

    solved = solve_gravity_prompt(prompt)
    examples, query_t = _gravity_prompt_parts(prompt)
    if solved["status"] != "solved":
        raise ValueError("Gravity C2 requires a solvable public prompt")
    independent = _gravity_verifier_fit(examples)
    if not independent["valid"] or not math.isclose(
        solved["trace"]["g_ols"], independent["g_ols"], rel_tol=1e-10, abs_tol=1e-10
    ):
        raise ValueError("Existing Gravity Solver and independent fit disagree")
    terms = []
    for time_text, distance_text in examples:
        t, d = float(time_text), float(distance_text)
        terms.append(
            {"time": time_text, "distance": distance_text, "t_squared_d": t * t * d, "t_fourth": t**4}
        )
    trace = dict(solved["trace"])
    trace.update(
        public_observations=terms,
        sum_t_squared_d=math.fsum(x["t_squared_d"] for x in terms),
        sum_t_fourth=math.fsum(x["t_fourth"] for x in terms),
    )
    return {
        "prompt": prompt,
        "task_type": "gravity",
        "answer": solved["answer"],
        "trace": trace,
        "source": "solver_generated_rendered",
        "verification_status": "accepted",
    }


def sft_next_numeric_witness(expression, rule):
    """Explain the existing rule using the actual operands and exact output string."""
    spec = NUMERIC24_RULE_BY_NAME[rule]
    left, right = _numeric_operands(expression, spec["parse"])
    operation = spec["operation"]
    value = _numeric_operation(operation, left, right)
    output = numeric_rule_output(rule, expression)
    if output is None or output != _numeric_verify_output(rule, expression):
        raise ValueError("Undefined operation or independent Numeric24 mismatch")
    arithmetic = {
        "add": f"{int(left)} + {int(right)}",
        "add_p1": f"{int(left)} + {int(right)} + 1",
        "add_m1": f"{int(left)} + {int(right)} - 1",
        "sub_lr": f"{int(left)} - {int(right)}",
        "sub_rl": f"{int(right)} - {int(left)}",
        "abs_sub": f"|{int(left)} - {int(right)}|",
        "mul": f"{int(left)} * {int(right)}",
        "mul_p1": f"{int(left)} * {int(right)} + 1",
        "mul_m1": f"{int(left)} * {int(right)} - 1",
        "max_mod_min": f"{max(int(left), int(right))} mod {min(int(left), int(right))}",
        "concat_lr": f"concatenate {left!r} then {right!r}",
        "concat_rl": f"concatenate {right!r} then {left!r}",
    }[operation]
    return {
        "expression": expression,
        "rule": rule,
        "left": left,
        "right": right,
        "arithmetic": arithmetic,
        "value": value,
        "format": spec["format"],
        "output": output,
    }
