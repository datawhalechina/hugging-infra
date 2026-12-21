"""Request one original completion at a time. No score, label or teacher is exposed."""

from dataclasses import dataclass
from typing import Callable

from utils.gravity_consistency import residual


@dataclass(frozen=True)
class Completion:
    text: str
    finish_reason: str
    tokens: int


def generate_until_consistent(
    prompt: str,
    draw: Callable[[str, str, int], Completion],
    *,
    limit: float = 0.008,
    candidates: int = 6,
    try_worked: bool = False,
):
    """draw(policy, prompt, zero_based_index) returns a sampled completion, including its EOS token count.

    Use policy 'dpo' with the format head, 'sft' and 'backup' without it.
    Online sampling may differ from a batched run. Replaying recorded candidates
    measures tokens saved for that particular stream, not wall-clock speedup.
    """
    if not 0 < limit < 1 or candidates < 1:
        raise ValueError("Invalid sampling settings")
    attempts = []
    for policy in ("dpo", "sft", "backup") if try_worked else ("dpo", "backup"):
        for index in range(1 if policy == "backup" else candidates):
            response = draw(policy, prompt, index)
            if response.tokens < 1:
                raise ValueError("Missing generation cost")
            err = residual(prompt, response.text, response.finish_reason)
            attempts.append(dict(policy=policy, index=index, residual=err, tokens=response.tokens))
            if policy == "backup" or (err is not None and err <= limit):
                return response, attempts
