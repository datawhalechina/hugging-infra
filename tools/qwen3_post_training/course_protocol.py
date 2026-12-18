"""CPU-only experiment protocol, panels, metrics and immutable manifests."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import statistics
from pathlib import Path

from utils.settings import MANIFEST, ROOT, SETTINGS, TASKSET


def relative_path(path):
    """The controller and its workers share one working directory."""
    return Path(os.path.relpath(path))


TASKS = ("numeral_system", "gravity", "equation_numeric")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_model(model, checksums):
    for name, expected in checksums.items():
        path = model / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing model file: {path}")
        if digest(path) != expected:
            raise ValueError(f"Model checksum mismatch: {path}")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    temp.replace(path)


def read_rows(path):
    return [
        json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows),
        encoding="utf-8",
    )


def csv_rows(split):
    with (TASKSET / "splits" / f"{split}.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def prompt_text(prompt, task, variant, prior=None):
    if variant != "original":
        raise ValueError(variant)
    return prompt


def check_protocol(run, config=None, *, source_root=ROOT):
    run = Path(run)
    p = read(run / "protocol.json")
    if p["project"] != SETTINGS or p["manifest_sha256"] != digest(MANIFEST):
        raise ValueError("Project settings or data manifest changed; use a new run_label")
    if config is not None and digest(config) != p["config_sha256"]:
        raise ValueError("Config changed: use a new run directory")
    for rel, sha in p["frozen_files"].items():
        if digest(run / rel) != sha:
            raise ValueError(f"Frozen panel/prior changed: {rel}")
    for rel, sha in p["sources"].items():
        if digest(source_root / rel) != sha:
            raise ValueError(f"Experiment source changed: {rel}; use a new run")
    for split, sha in p["split_sha256"].items():
        if digest(TASKSET / f"splits/{split}.csv") != sha:
            raise ValueError("Dataset changed")
    if digest(TASKSET / "real_train_traces.jsonl") != p["traces_sha256"]:
        raise ValueError("Teacher data changed")
    return p


def metrics(rows):
    """Output length includes every generated token, also on failed/truncated rows."""
    out = {}
    for task in sorted({r["task_type"] for r in rows}):
        group = [r for r in rows if r["task_type"] == task]
        n = len(group)
        good = sum(bool(r["correct"]) for r in group)
        tokens = [len(r["completion_token_ids"]) for r in group]
        correct_tokens = [len(r["completion_token_ids"]) for r in group if r["correct"]]
        # Wilson interval communicates how small the screening panels are.
        z = 1.96
        frac = good / n
        denom = 1 + z * z / n
        center = (frac + z * z / (2 * n)) / denom
        radius = z * math.sqrt(frac * (1 - frac) / n + z * z / (4 * n * n)) / denom
        out[task] = {
            "n": n,
            "correct": good,
            "accuracy": frac,
            "accuracy_wilson95": [center - radius, center + radius],
            "truncated": sum(bool(r["truncated"]) for r in group),
            "truncation_rate": sum(bool(r["truncated"]) for r in group) / n,
            "mean_output_tokens": statistics.mean(tokens),
            "total_output_tokens": sum(tokens),
            "mean_correct_output_tokens": statistics.mean(correct_tokens) if correct_tokens else None,
            "max_output_tokens": max(tokens),
        }
        if task == "gravity" and any("gravity_process" in r for r in group):
            out[task]["process"] = {
                s: sum(r.get("gravity_process", {}).get("status") == s for r in group)
                for s in ("verified", "contradictory", "unverifiable")
            }
        for field, metric in (
            ("exact_trace_pass", "exact_trace_pass_rate"),
            ("format_valid", "format_valid_rate"),
        ):
            available = [r for r in group if field in r]
            out[task][metric] = (
                sum(bool(r[field]) for r in available) / len(available) if available else None
            )
            out[task][metric + "_verified_n"] = len(available)
        rewarded = [r for r in group if "reward_components" in r]
        out[task]["reward_mean"] = (
            statistics.mean(r["reward_components"]["combined"] for r in rewarded) if rewarded else None
        )
    return out
