import math
import re

ROMAN_GRAMMAR = re.compile(r"M{0,3}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})")
ROMAN_VALUES = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}


def arabic_to_roman(number):
    if not isinstance(number, int) or isinstance(number, bool) or not 1 <= number <= 3999:
        raise ValueError("标准范围为 1..3999")
    thousands = ("", "M", "MM", "MMM")
    hundreds = ("", "C", "CC", "CCC", "CD", "D", "DC", "DCC", "DCCC", "CM")
    tens = ("", "X", "XX", "XXX", "XL", "L", "LX", "LXX", "LXXX", "XC")
    ones = ("", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX")
    return (
        thousands[number // 1000]
        + hundreds[number // 100 % 10]
        + tens[number // 10 % 10]
        + ones[number % 10]
    )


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


def normalize_answer_text(value):
    text = str(value).strip()
    # Remove paired presentation wrappers, preserving literal operators (*, $, `).
    for wrapper in ("```", "**", "$$", "`", "$"):
        if text.startswith(wrapper) and text.endswith(wrapper) and len(text) > 2 * len(wrapper):
            text = text[len(wrapper) : -len(wrapper)].strip()
    text = re.sub(r"^```(?:text|json)?\s*|\s*```$", "", text, flags=re.I).strip()
    for _ in range(3):
        text = re.sub(r"\\(?:text|mathrm|mathbf)\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\\([{}#$%&_])", r"\1", text)
    return text.strip()


def boxed_values(text):
    values = []
    for match in re.finditer(r"\\boxed\{", text):
        start = match.end()
        depth = 1
        end = start
        while end < len(text) and depth:
            if text[end] == "{" and (end == 0 or text[end - 1] != "\\"):
                depth += 1
            elif text[end] == "}" and (end == 0 or text[end - 1] != "\\"):
                depth -= 1
            end += 1
        if depth == 0:
            values.append(text[start : end - 1])
    return values


def extract_final_answer(text, task_type):
    text = str(text).rsplit("</think>", 1)[-1].replace("<|im_end|>", "").replace("<|endoftext|>", "")
    boxed = boxed_values(text)
    if boxed:
        return normalize_answer_text(boxed[-1]), "boxed"
    tagged = re.findall(
        r"<(?P<tag>final|answer)>\s*(?P<value>.*?)\s*</(?P=tag)>", text, flags=re.I | re.S
    )
    if tagged:
        return normalize_answer_text(tagged[-1][1]), "tagged"
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    label = r"(?:final answer|answer|最终答案|最终输出)"
    for line in reversed(lines):
        # Handle a bullet and a bold label before checking for whole-line emphasis.
        # In the answer itself a leading or trailing '*' can be a literal operator.
        line = re.sub(r"^\*\s+", "", line)
        line = re.sub(rf"^\*\*({label}\s*[:：]?)\*\*", r"\1", line, flags=re.I)
        for wrapper in ("***", "**", "*"):
            if line.startswith(wrapper) and line.endswith(wrapper):
                line = line[len(wrapper) : -len(wrapper)].strip()
                break
        labeled = re.match(rf"^{label}\s*[:：]\s*(.+)$", line, flags=re.I)
        if labeled:
            return normalize_answer_text(labeled.group(1)), "final_label"
    if lines:
        candidate = normalize_answer_text(lines[-1])
        pattern = (
            r"[IVXLCDM]+"
            if task_type == "numeral_system"
            else (
                r"(?:[-+]?\d+(?:\.\d+)?|[^\w\s]\d+|\d+[^\w\s])"
                if task_type == "equation_numeric"
                else r"[-+]?\d+(?:\.\d+)?"
            )
        )
        if re.fullmatch(pattern, candidate):
            return candidate, "standalone_final_line"
    return None, "unmarked_or_empty"


def official_numeric_match(predicted, expected):
    try:
        p, e = float(predicted), float(expected)
    except (TypeError, ValueError):
        return False
    return math.isfinite(p) and math.isfinite(e) and math.isclose(p, e, rel_tol=1e-2, abs_tol=1e-5)


def verify_answer(task_type, predicted, expected, query_number=None):
    if predicted is None:
        return False, "not_extracted"
    p, e = normalize_answer_text(predicted), normalize_answer_text(expected)
    if task_type == "numeral_system":
        try:
            value = canonical_roman_to_int(p)
            target = canonical_roman_to_int(e)
            return value == target and (
                query_number is None or value == query_number
            ), "canonical_roman_independent_parser"
        except ValueError:
            return False, "invalid_roman_format"
    if task_type in {"gravity", "equation_numeric"}:
        pattern = (
            r"(?:[-+]?\d+(?:\.\d+)?|[^\w\s]\d+|\d+[^\w\s])"
            if task_type == "equation_numeric"
            else r"[-+]?\d+(?:\.\d+)?"
        )
        if not re.fullmatch(pattern, p):
            return False, "invalid_numeric_format"
        # Numeric24 includes literal operator prefixes/suffixes. Retain exact text fallback.
        return official_numeric_match(p, e) or p == e, "official_math_isclose_or_exact_text"
    raise ValueError("非本轮任务")


def verify_completed_output(task, prompt, output, expected, finish_reason):
    provisional, method = extract_final_answer(output, task)
    if finish_reason != "stop":
        return {
            "extracted_answer": None,
            "provisional_extracted_answer": provisional,
            "extraction_success": False,
            "format_valid": False,
            "correct": False,
            "extraction_method": method,
            "verification_method": "truncated_output"
            if finish_reason == "length"
            else "incomplete_output",
        }
    query = parse_numeral_prompt(prompt)[1] if task == "numeral_system" else None
    correct, verification = verify_answer(task, provisional, expected, query)
    return {
        "extracted_answer": provisional,
        "provisional_extracted_answer": provisional,
        "extraction_success": provisional is not None,
        "format_valid": provisional is not None and not verification.startswith("invalid_"),
        "correct": bool(correct),
        "extraction_method": method,
        "verification_method": verification,
    }


def verify_thinking_output(task, prompt, output, expected, finish_reason):
    """Score only the visible final answer. Keep truncation in the denominator."""
    text = str(output)
    _, marker, final = text.rpartition("</think>")
    closed = bool(marker) and text.count("</think>") == 1 and "<think>" not in final
    score = verify_completed_output(task, prompt, final if closed else "", expected, finish_reason)
    if not closed:
        score.update(
            correct=False,
            extraction_success=False,
            format_valid=False,
            extraction_method="unclosed_thinking",
        )
    return score


def verify_visible_output(task, prompt, output, expected, finish_reason):
    """Qwen3 关闭 Thinking 时，空思考块在提示中。只给正常结束的正文末行评分。"""
    text = str(output).strip()
    malformed = "<think>" in text or "</think>" in text
    last = text.splitlines()[-1] if text and not malformed else ""
    score = verify_completed_output(task, prompt, last, expected, finish_reason)
    if malformed:
        score.update(
            correct=False,
            extraction_success=False,
            format_valid=False,
            extraction_method="unexpected_thinking",
        )
    return score


def score_completion(row, official):
    """Select the verifier from the registered template, never from the answer."""
    thinking = row.get("thinking_enabled", True)
    verify = official["verify_thinking_output" if thinking else "verify_visible_output"]
    score = verify(
        row["task_type"],
        row.get("original_prompt", row["prompt"]),
        row["completion"],
        row["expected_answer"],
        row["finish_reason"],
    )
    return dict(
        correct=score["correct"],
        predicted=score["extracted_answer"],
        extraction_method=score["extraction_method"],
        verification_method=score["verification_method"],
        verifier_version="teaching_final_v3" if thinking else "teaching_visible_v2",
    )
