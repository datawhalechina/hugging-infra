"""Run an open practice from its directory; importing this module never starts training."""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from types import SimpleNamespace

from utils import PROJECT
from utils.course import BASE_CHECKSUMS, CONFIG, Course, check_data, prepare
from utils.course_protocol import check_model, digest, read, write
from utils.settings import ASCEND, LABEL, MODEL, PROFILE, RESULTS, RUN, SETTINGS, require_label
from utils.teaching_run import WindowEnded, checked

STAGES = ("contract_check", "check", "check-model", "prepare", "smoke", "notebooks",
          "train", "close", "status", "full")


def contract_check():
    """An offline example: compare raw group rewards and normalized advantages."""
    import torch
    from utils.grpo import group_advantage

    rewards = torch.tensor([[0., 1., 0., 1.], [1., 1., 1., 1.]])
    advantages, mean, std = group_advantage(rewards)
    torch.testing.assert_close(advantages, torch.tensor([[-1., 1., -1., 1.], [0.] * 4]))
    return dict(evidence="cpu_example", profile=PROFILE, mean=mean.tolist(), std=std.tolist(),
                advantages=advantages.tolist(), decision="pending")


def preflight():
    # Release the probe's device context before the training controller measures idle memory.
    command = [sys.executable, "tools/environment_preflight.py", "--profile", PROFILE, "--native-bf16"]
    result = subprocess.run(command, cwd=PROJECT.parents[2], capture_output=True, encoding="utf-8",
                            env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    if result.returncode:
        raise RuntimeError(result.stderr or result.stdout)
    report = json.loads(result.stdout)
    if not report["ready"]:
        raise RuntimeError(report["reasons"])
    if not ASCEND:
        if os.name != "nt" or report["gpu_device_count"] != 1 or "5090" not in report["runtime"]["device"]:
            raise RuntimeError("Use one RTX 5090 on Windows")
        if os.getenv("CUDA_VISIBLE_DEVICES", "0") != "0":
            raise RuntimeError("CUDA worker and nvidia-smi must both target physical device 0")
    return report["runtime"]


def register():
    if not (RUN / "protocol.json").exists():
        prepare(RUN)
    protocol = checked(RUN, CONFIG)
    if protocol["base_files"] != read(BASE_CHECKSUMS):
        raise ValueError("Base model manifest changed")
    return digest(RUN / "protocol.json")


def train():
    """同一标签串行执行。时间用完只保存进度；下一窗口从未完成的作业开始。"""
    from utils.course_run import live_lock

    args = SimpleNamespace(run_dir=RUN, config=CONFIG, model=MODEL,
                           hours=SETTINGS["gates"]["resource_budget"]["hours_per_window"],
                           training_python=Path(sys.executable), inference_python=Path(sys.executable))
    if ASCEND:
        from utils.ascend import check_npu
        info = check_npu()
        args.ascend = {key: info[key] for key in ("name", "visible", "torch", "torch_npu")}
    else:
        from utils.course_run import idle_device
        args.gpu = "0"
        idle_device(args.gpu)
    with live_lock(RUN):
        if (RUN / "report.json").exists():
            raise FileExistsError("Run finished. Use close or a new run_label.")
        # 只在拿到独占锁后清除上一个窗口的暂停标志。历史阶段记录仍然保留。
        (RUN / "pause.json").unlink(missing_ok=True)
        try:
            result = Course(args).execute()
        except WindowEnded as error:
            result = dict(status="paused", job=str(error), decision="pending")
            write(RUN / "pause.json", result)
            return result
        write(RUN / "report.json", result)
        return result


def run_stage(stage, record):
    if stage == "prepare":
        return dict(protocol_sha256=register())
    if stage == "close":
        from utils.decision import close
        return close()
    if stage == "notebooks":
        from utils.notebooks import execute
        if ASCEND:
            record["runtime"]["device_snapshot"] = preflight()
            check_model(MODEL, read(BASE_CHECKSUMS))
        check_data()
        return execute()
    if stage == "full":
        register()
        if not (RUN / "state.json").exists():
            execute_stage("smoke")
        result = execute_stage("train")
        return result if result["status"] == "paused" else execute_stage("close")
    if stage not in ("smoke", "train"):
        raise ValueError(stage)
    if not (RUN / "protocol.json").is_file():
        raise RuntimeError("Run prepare first")
    checked(RUN, CONFIG)
    check_model(MODEL, read(BASE_CHECKSUMS))
    record["runtime"]["device_snapshot"] = preflight()
    if stage == "smoke":
        from utils.smoke import smoke
        if ASCEND:
            from utils.ascend import check_npu
            record["bf16"] = check_npu()
        result = smoke(MODEL)
        if result["device"] != ("npu:0" if ASCEND else "cuda:0"):
            raise RuntimeError("Unexpected update device")
        write(RUN / "probe.json", dict(protocol_sha256=digest(RUN / "protocol.json"),
                                       runtime=record["runtime"], update=result))
        return result
    probe = read(RUN / "probe.json")
    if (probe["protocol_sha256"] != digest(RUN / "protocol.json")
            or probe["runtime"] != record["runtime"] or not probe["update"]["max_delta"] > 0):
        raise ValueError("Run smoke with this protocol and environment before training")
    return train()


def execute_stage(stage):
    if stage == "contract_check":
        return contract_check()
    if stage == "check":
        return check_data()
    if stage == "check-model":
        files = read(BASE_CHECKSUMS)
        check_model(MODEL, files)
        return {"verified_files": len(files)}
    if stage == "status":
        return progress()
    if stage != "notebooks":
        require_label()
    versions = {}
    for package in ("torch", "torch-npu", "transformers", "peft", "accelerate", "numpy"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    runtime = dict(profile=PROFILE, platform=platform.platform(), python=platform.python_version(),
                   packages=versions)
    record = dict(stage=stage, config=SETTINGS, runtime=runtime, status="failed")
    start = time.monotonic()
    stamp = time.time_ns()
    try:
        result = run_stage(stage, record)
        record.update(status=result.get("status", "completed"), result=result)
        return result
    except (Exception, KeyboardInterrupt) as error:
        record["failure"] = repr(error)
        raise
    finally:
        record["wall_seconds"] = time.monotonic() - start
        write(RESULTS / "stages" / f"{stamp}_{stage}.json", record)


def progress():
    """状态来自该标签的记录，不把尚未执行或暂停的轮次计作完成。"""
    state = read(RUN / "state.json") if (RUN / "state.json").exists() else {}
    jobs = state.get("jobs", {})
    report = RUN / "report.json"
    phase = "prepared" if (RUN / "protocol.json").exists() else "not_started"
    if (RUN / "probe.json").exists():
        phase = "probed"
    if jobs:
        latest_job = next(reversed(jobs))
        phase = jobs[latest_job]["guard"]["status"]
        if phase == "completed":
            phase = "in_progress"
    if (RUN / "pause.json").is_file():
        phase = "paused"
    if report.is_file():
        phase = read(report)["status"]
    return dict(label=LABEL, phase=phase, jobs=len(jobs), report=report.is_file(),
                completed_jobs=sum(j["guard"]["status"] == "completed" for j in jobs.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES, nargs="?", default="contract_check")
    args = parser.parse_args()
    result = execute_stage(args.stage)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if result.get("status") not in (None, "completed", "ok"):
        raise SystemExit(2)
