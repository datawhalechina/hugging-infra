"""Prompt-only consistency check for sampled Gravity answers. Never synthesizes an answer."""

import re
from math import fsum, isfinite

from utils.teaching_gravity import BOX

OBSERVATION = re.compile(r"For t = (\d+(?:\.\d+)?)s, distance = (\d+(?:\.\d+)?) m")
QUERY = re.compile(r"(?:determine|calculate) the falling distance for t = (\d+(?:\.\d+)?)s", re.I)


def observations(prompt):
    pairs = [(float(t), float(y)) for t, y in OBSERVATION.findall(prompt)]
    queries = QUERY.findall(prompt)
    if len(queries) != 1 or len(pairs) < 2 or len(pairs) != prompt.count("For t"):
        raise ValueError("Incomplete public Gravity observations")
    query = float(queries[0])
    if not (isfinite(query) and query > 0 and all(isfinite(t + y) and min(t, y) > 0 for t, y in pairs)):
        raise ValueError("Invalid Gravity observations")
    return query, pairs


def residual(prompt, completion, finish_reason):
    """Back-project the proposed distance to all observation times. No fitted g or answer key."""
    if finish_reason != "stop" or not completion.strip() or re.search(r"</?think>", completion):
        return None
    box = BOX.fullmatch(completion.strip().splitlines()[-1])
    if not box or completion.count(r"\boxed") != 1:
        return None
    distance = float(box[1])
    if not isfinite(distance) or distance <= 0:
        return None
    q, pairs = observations(prompt)
    error = fsum(abs(distance * (t / q) ** 2 - d) for t, d in pairs) / fsum(d for _, d in pairs)
    return error if isfinite(error) else None


def first_consistent(prompt, candidates, limit):
    """Select in generation order. Only text and finish reasons cross this interface."""
    if not 0 < limit < 1 or not candidates:
        raise ValueError("Expected at least one candidate and a fractional tolerance")
    errors = [residual(prompt, text, reason) for text, reason in candidates]
    index = next((i for i, e in enumerate(errors) if e is not None and e <= limit), None)
    return index, errors
