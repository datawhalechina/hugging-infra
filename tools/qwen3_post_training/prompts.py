import pandas as pd

from utils import scoring
from utils.course_protocol import TASKS, csv_rows

SEED = 42
TARGET_TASKS = TASKS
_baseline_verifier = vars(scoring)
# 24 条 Equation Numeric 规则，保持与可选 01_Synthetic_Data_Engineering.ipynb 的 Prior Specification 一致。
NUMERIC24_RULES = [
    {"name": "sub", "formula": "AB - CD, raw", "family": "normal", "group": "sub_or_mod_like"},
    {"name": "absdiff", "formula": "|AB - CD|, raw", "family": "normal", "group": "sub_or_mod_like"},
    {
        "name": "absdiff_prefix",
        "formula": "|AB - CD| with operator prefix",
        "family": "normal",
        "group": "sub_or_mod_like",
    },
    {"name": "join", "formula": "AB concatenated with CD", "family": "join", "group": "join_like"},
    {"name": "join_swap", "formula": "CD concatenated with AB", "family": "join", "group": "join_like"},
    {"name": "add", "formula": "AB + CD", "family": "normal", "group": "add_like"},
    {"name": "add_p1", "formula": "AB + CD + 1", "family": "normal", "group": "add_like"},
    {"name": "add_m1", "formula": "AB + CD - 1", "family": "normal", "group": "add_like"},
    {"name": "mul", "formula": "AB * CD", "family": "normal", "group": "mul_like"},
    {"name": "mul_p1", "formula": "AB * CD + 1", "family": "normal", "group": "mul_like"},
    {"name": "mul_m1", "formula": "AB * CD - 1", "family": "normal", "group": "mul_like"},
    {
        "name": "maxmodmin",
        "formula": "max(AB, CD) mod min(AB, CD)",
        "family": "normal",
        "group": "sub_or_mod_like",
    },
    {"name": "flip_add", "formula": "reverse(BA + DC)", "family": "flip", "group": "add_like"},
    {"name": "flip_add_p1", "formula": "reverse(BA + DC + 1)", "family": "flip", "group": "add_like"},
    {"name": "flip_add_m1", "formula": "reverse(BA + DC - 1)", "family": "flip", "group": "add_like"},
    {"name": "flip_mul", "formula": "reverse(BA * DC)", "family": "flip", "group": "mul_like"},
    {"name": "flip_mul_p1", "formula": "reverse(BA * DC + 1)", "family": "flip", "group": "mul_like"},
    {"name": "flip_mul_m1", "formula": "reverse(BA * DC - 1)", "family": "flip", "group": "mul_like"},
    {
        "name": "flip_absdiff",
        "formula": "reverse(|BA - DC|)",
        "family": "flip",
        "group": "sub_or_mod_like",
    },
    {
        "name": "flip_maxmodmin",
        "formula": "reverse(max(BA, DC) mod min(BA, DC))",
        "family": "flip",
        "group": "sub_or_mod_like",
    },
    {
        "name": "flip_sub_prefix",
        "formula": "reverse(BA - DC), preserving a negative sign as an operator prefix",
        "family": "flip",
        "group": "sub_or_mod_like",
    },
    {
        "name": "flip_sub_suffix",
        "formula": "reverse(DC - BA), appending the operator for a negative result",
        "family": "flip",
        "group": "sub_or_mod_like",
    },
    {
        "name": "flip_absdiff_prefix",
        "formula": "operator-prefixed reverse(|BA - DC|)",
        "family": "flip",
        "group": "sub_or_mod_like",
    },
    {
        "name": "flip_absdiff_suffix",
        "formula": "reverse(|BA - DC|) followed by the operator",
        "family": "flip",
        "group": "sub_or_mod_like",
    },
]

EQUATION_PRIOR_TEXT = (
    """Equation Numeric prior (candidate rules, not the current hidden assignment):
- Each expression has exactly two decimal-digit operands: AB<operator>CD.
- AB_CD parses left=AB, right=CD. BA_DC parses left=reverse(AB), right=reverse(CD).
- Candidate arithmetic/output rules are:
"""
    + "\n".join(f"  - {rule['name']}: {rule['formula']}" for rule in NUMERIC24_RULES)
    + """
- Global constraints:
  1. All non-join rules in one prompt use either the normal or flipped operand family.
  2. At most one non-join rule is selected from each group: sub_or_mod_like, add_like, mul_like.
  3. join and join_swap are join_like exceptions and may coexist with other groups.
  4. If the query operator is absent from examples, classify it as Guess. If valid outputs differ, acknowledge ambiguity in reasoning and give one best-supported prediction in the box.
- Always distinguish Deduce (query operator appeared in examples) from Guess (query operator did not appear).
"""
)

GRAVITY_PRIOR_TEXT = """Gravity prior:
- Use distance = 0.5 * g * t^2, with t in seconds, distance in meters, and g in m/s^2.
- Invert the formula: g = 2*d/t^2. With rounded examples use g = 2*sum(t_i^2*d_i)/sum(t_i^4).
- Estimate the current question's g independently from its own public examples.
- Keep the observed numeric precision and use the official numeric tolerance.
- Do not assume g=9.8 and do not reuse g inferred from another question.
"""

BIT_PRIOR_TEXT = """Bit Manipulation prior:
- Values are unsigned 8-bit bytes; every result is masked to 0..255 and printed as 8 bits.
- Legal expressions use x, NOT, SHL, SHR, ROTL, ROTR, AND, OR, XOR.
- SHL/SHR shift by k in 0..7; ROTL/ROTR rotate within 8 bits.
- Grammar: expr := x | NOT(expr) | SHL(expr,k) | SHR(expr,k) | ROTL(expr,k) | ROTR(expr,k) | AND(expr,expr) | OR(expr,expr) | XOR(expr,expr).
- Infer the hidden expression from all input-output examples; the expression itself is not supplied.
"""

ROMAN_PRIOR_TEXT = """Roman numeral examples: 1=I, 2=II, 3=III, 4=IV, 5=V, 6=VI, 7=VII, 8=VIII, 9=IX, 10=X.
Use L=50, C=100, D=500 and M=1000. Combine place values in descending order, using IV, IX, XL, XC, CD and CM.
"""

TASK_PRIOR_TEXT = {
    "numeral_system": ROMAN_PRIOR_TEXT,
    "gravity": GRAVITY_PRIOR_TEXT,
    "equation_numeric": EQUATION_PRIOR_TEXT,
    "bit_manipulation": BIT_PRIOR_TEXT,
}

assert len(NUMERIC24_RULES) == 24
assert all(
    "ground truth" not in text.lower() and "hidden_rule" not in text.lower()
    for text in TASK_PRIOR_TEXT.values()
)

PROMPT_COMPONENTS = {
    "P0": (),
    "P1": ("output_contract",),
    "P2": ("output_contract", "structured_reasoning"),
    "P3": ("output_contract", "structured_reasoning", "human_prior"),
    "P4": ("output_contract", "structured_reasoning", "human_prior", "train_few_shot"),
    "P5": (
        "output_contract",
        "structured_reasoning",
        "human_prior",
        "train_few_shot",
        "verify_before_answer",
    ),
}

OUTPUT_CONTRACT_TEXT = """Output contract:
- Keep the reasoning concise and auditable.
- Put exactly one final answer in \\boxed{...}.
"""

OUTPUT_FORMAT_BY_TASK = {
    "numeral_system": "Write the answer in uppercase Roman numerals.",
    "gravity": "Write the distance as a decimal number in meters, with only the number inside the box.",
    "equation_numeric": "Copy the resulting string exactly, including any leading zeros, sign, or operator prefix or suffix.",
}

STRUCTURED_REASONING_TEXT = """Structured reasoning procedure:
1. Parse every example and the Query without skipping rows.
2. List candidate rules or expressions supported by the examples.
3. Check each candidate against all examples and apply the task's global constraints.
4. Decide whether the Query is Deduce or Guess and whether its answer is unique.
5. Compute the Query only after the previous checks; then follow the output contract.
"""

VERIFY_BEFORE_ANSWER_TEXT = """Verify-before-answer:
- Recalculate every displayed example with the selected candidate before answering.
- If multiple candidates remain but produce different Query outputs, note uncertainty in reasoning and put your best-supported prediction in the single final box.
- If candidates are semantically different but agree on this Query, mark the answer as answer-equivalent.
- Do not transfer a hidden rule, parameter, or operator mapping from a Few-shot example to the current question.
"""


def choose_train_few_shot(task_type: str, count: int = 2, query=None) -> list[dict[str, str]]:
    """Deterministic seeded Train-only sample; never choose by smallest ID."""
    train_df = pd.DataFrame(csv_rows("train"))
    pool = train_df[train_df["task_type"] == task_type].copy()
    if task_type == "numeral_system" and query is not None:
        parse = _baseline_verifier["parse_numeral_prompt"]

        def exposes(prompt):
            examples, target = parse(prompt)
            return target == query or any(value == query for value, _ in examples)

        pool = pool[~pool.prompt.map(exposes)]
    task_seed = {"gravity": 1, "equation_numeric": 2, "bit_manipulation": 3, "numeral_system": 4}[
        task_type
    ]
    selected = pool.sample(n=min(int(count), len(pool)), random_state=SEED + task_seed)
    return [
        {
            "id": str(row.id),
            "task_type": str(row.task_type),
            "prompt": str(row.prompt),
            "answer": str(row.answer),
            "source_split": "train",
        }
        for row in selected.itertuples(index=False)
    ]


def _few_shot_text(task_type: str, target_prompt: str) -> tuple[str, list[str]]:
    query = (
        _baseline_verifier["parse_numeral_prompt"](target_prompt)[1]
        if task_type == "numeral_system"
        else None
    )
    examples = choose_train_few_shot(task_type, count=2, query=query)
    blocks = []
    ids = []
    for index, example in enumerate(examples, start=1):
        ids.append(example["id"])
        blocks.append(
            f"### Train demonstration {index} (task={task_type})\n"
            f"Problem:\n{example['prompt']}\n"
            f"Reference final answer: {example['answer']}\n"
        )
    text = (
        "Few-shot note: demonstrations are independent questions. Their hidden rule or parameter does not transfer to the current question.\n"
        + "\n".join(blocks)
    )
    return text, ids


def build_prompt_variants(row: pd.Series) -> tuple[dict[str, str], dict[str, object]]:
    """Build cumulative P0-P5 prompts without reading the target answer."""
    task_type = str(row["task_type"])
    original_prompt = str(row["prompt"])
    assert task_type in TARGET_TASKS
    p0 = original_prompt
    p1 = f"{p0}\n\n{OUTPUT_CONTRACT_TEXT}- {OUTPUT_FORMAT_BY_TASK[task_type]}\n"
    procedure = {
        "gravity": "Use all observed time-distance pairs. Check units and retain precision until the final distance.",
        "numeral_system": "Identify the queried number, split it into place values and combine the mapped symbols.",
        "equation_numeric": STRUCTURED_REASONING_TEXT,
    }[task_type]
    p2 = p1 + "\n" + procedure
    p3 = p2 + "\n" + TASK_PRIOR_TEXT[task_type]
    few_shot_text, few_shot_ids = _few_shot_text(task_type, original_prompt)
    p4 = p3 + "\n" + few_shot_text
    verify = {
        "gravity": "Check the fitted constant against the observations and substitute the query time again.",
        "numeral_system": "Convert the result back to the queried number and check canonical spelling.",
        "equation_numeric": VERIFY_BEFORE_ANSWER_TEXT,
    }[task_type]
    p5 = p4 + "\n" + verify
    variants = {"P0": p0, "P1": p1, "P2": p2, "P3": p3, "P4": p4, "P5": p5}
    metadata = {
        "sample_id": str(row["id"]),
        "task_type": task_type,
        "few_shot_source_split": "train",
        "few_shot_ids": few_shot_ids,
        "target_answer_injected": False,
        "target_hidden_rule_injected": False,
        "components": PROMPT_COMPONENTS,
    }
    return variants, metadata
