"""Load project-specific workers first, then the shared course modules."""

from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
SHARED = PROJECT.parents[2] / "tools" / "qwen3_post_training"
__path__.append(str(SHARED))
