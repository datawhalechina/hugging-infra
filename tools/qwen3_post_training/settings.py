"""One configuration per open practice. Resolve all paths relative to its source."""
import json
import math
import os
import re
from pathlib import Path

import yaml

from utils import PROJECT

ROOT = Path(os.path.relpath(PROJECT))
ASCEND = PROJECT.name == "X03_qwen3_post_training_ascend_910b2"
PROFILE = "PT-RL-ASCEND-910B2" if ASCEND else "PT-QWEN3-CUDA"
TEMPLATE = PROJECT / "project_config.example.yaml"
LOCAL = PROJECT / "project_config.yaml"
CONFIG_FILE = LOCAL if LOCAL.is_file() else TEMPLATE
PLACEHOLDER = "replace_with_unique_label"


def validate(cfg):
    if not isinstance(cfg, dict) or cfg.get("schema_version") != "open-practice-project/v1":
        raise ValueError("Expected open-practice-project/v1")
    if cfg["semantic_id"] != PROJECT.name.replace("_", "-") or cfg["project"]["environment_profile"] != PROFILE:
        raise ValueError("Project or hardware profile mismatch")
    label = cfg["run_label"]
    if not isinstance(label, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,39}", label):
        raise ValueError("Invalid run_label")
    for key in ("model", "data"):
        name = cfg["paths"][key]
        if not isinstance(name, str) or not name.strip() or Path(name).is_absolute() or Path(name).drive:
            raise ValueError(f"Expected a relative {key} path")
    results = PROJECT.parents[2] / "benchmarks" / "results" / PROJECT.name
    if cfg["outputs"]["directory"] != f"../../../benchmarks/results/{PROJECT.name}":
        raise ValueError("Unexpected outputs.directory")
    if not (results / label).resolve().is_relative_to(results.resolve()):
        raise ValueError("Result directory escapes project")
    course = json.loads((PROJECT / "configs/course.json").read_text(encoding="utf-8"))
    work = cfg["workload"]
    if (work["seed"] != course["seed"] or [work["training_seed"]] != course["training_seeds"]
            or work["model_revision"] != course["model_revision"] or work["data_manifest"] != "manifest.json"):
        raise ValueError("Workload differs from the frozen course protocol")
    budget = cfg["gates"]["resource_budget"]
    hours = budget["hours_per_window"]
    if type(hours) not in (int, float) or not math.isfinite(hours) or not 0 < hours <= 24:
        raise ValueError("hours_per_window must be in (0, 24]")
    if budget["device_limit_bytes"] != course["device_limit_bytes"]:
        raise ValueError("Memory budget differs from the frozen course protocol")
    quality = cfg["gates"]["quality"]
    for key in ("minimum_total_gain", "maximum_loss_per_task"):
        if type(quality[key]) is not int or quality[key] < 0:
            raise ValueError(f"Invalid quality gate: {key}")
    return cfg


SETTINGS = validate(yaml.safe_load(CONFIG_FILE.read_text(encoding="utf-8")))
TASKSET = ROOT / SETTINGS["paths"]["data"]
MODEL = ROOT / SETTINGS["paths"]["model"]
MANIFEST = TASKSET / SETTINGS["workload"]["data_manifest"]
LABEL = SETTINGS["run_label"]
RESULTS = ROOT / SETTINGS["outputs"]["directory"] / ("lessons" if LABEL == PLACEHOLDER else LABEL)
RUN = RESULTS / "experiment"


def require_label():
    if LABEL == PLACEHOLDER:
        raise ValueError("Copy project_config.example.yaml to project_config.yaml and set a unique run_label")
