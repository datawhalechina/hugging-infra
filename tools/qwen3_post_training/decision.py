"""Recompute the paired base/SFT comparison from the current run only."""
from collections import defaultdict
from pathlib import Path

from utils import scoring
from utils.course import CONFIG
from utils.course_protocol import digest, read, read_rows, write
from utils.settings import LABEL, PROFILE, RESULTS, RUN, SETTINGS
from utils.teaching_evaluation import score_completion
from utils.teaching_run import checked, completed_job, verify_checkpoint


def compare(scores, gates):
    """按题型计算净增益。新增和丢失都保留，避免用相同均值掩盖答对题目的交换。"""
    changes = {}
    for task, groups in scores.items():
        before, after = groups["base"], groups["sft"]
        changes[task] = dict(base=len(before), sft=len(after), gain=len(after - before),
                            loss=len(before - after), delta=len(after) - len(before))
    deltas = [row["delta"] for row in changes.values()]
    passed = sum(deltas) >= gates["minimum_total_gain"] and min(deltas) >= -gates["maximum_loss_per_task"]
    return changes, "accept" if passed else "tune"


def save_decision(result):
    """重复验收应完全一致。若证据变了，不能用新结论覆盖原记录。"""
    output = RESULTS / "decision.json"
    if output.exists():
        if read(output) != result:
            raise ValueError("Result changed after close. Use a new label.")
    else:
        write(output, result)
    return result


def close():
    if not (RUN / "report.json").is_file():
        return dict(status="incomplete", decision="pending", reason="Missing report.json")
    protocol = checked(RUN, CONFIG)
    report = read(RUN / "report.json")
    if report["status"] not in ("completed", "gravity_floor_failed"):
        raise ValueError("Unexpected report status")
    protocol_hash = digest(RUN / "protocol.json")
    state = read(RUN / "state.json")
    probe = read(RUN / "probe.json")
    if (state["execution"]["protocol_sha256"] != protocol_hash
            or probe["protocol_sha256"] != protocol_hash or probe["runtime"]["profile"] != PROFILE
            or not probe["update"]["max_delta"] > 0 or state.get("guard_abort")):
        raise ValueError("Protocol, device or admission check mismatch")
    peak = 0
    for key, job in state["jobs"].items():
        guard = job["guard"]
        if (not completed_job(RUN, state, key) or guard["memory_check"] != "sampled_pass"
                or guard["samples"] <= 0 or guard["memory_limit_bytes"] != protocol["config"]["device_limit_bytes"]
                or read(Path(job["output"]) / "guard.json") != guard):
            raise ValueError(f"Incomplete job or invalid guard: {key}")
        peak = max(peak, guard["device_peak_sampled_bytes"])
    if peak >= protocol["config"]["device_limit_bytes"]:
        raise ValueError("Memory ceiling exceeded")

    result = dict(schema_version="qwen3-paired-decision/v1", semantic_id=SETTINGS["semantic_id"],
                  run_label=LABEL, status=report["status"], scope="base_vs_sft",
                  runtime=probe["runtime"], gates=SETTINGS["gates"], sampled_peak_bytes=peak,
                  job_seconds=sum(j["guard"]["wall_seconds"] for j in state["jobs"].values()),
                  hashes={key: digest(RUN / key) for key in
                          ("report.json", "protocol.json", "state.json", "probe.json")})
    # 不合格的分支在选点前结束，不能索要不存在的 selection 或伪造零分成绩。
    seed, = protocol["config"]["training_seeds"]
    branch = state["methods"][f"sft_{seed}"]
    if report["status"] == "gravity_floor_failed":
        if (branch["selected"] is not None or branch["status"] != "no_eligible_tune"
                or len(branch["history"]) != protocol["config"]["sft"]["max_rounds"]
                or any(r["selection_key"] is not None for r in branch["history"])):
            raise ValueError("SFT selection and rejection disagree")
        return save_decision(dict(result, decision="reject", reason=report["status"]))

    selection = read(RUN / "selection.json")
    if (selection["protocol"] != protocol_hash
            or selection["models"]["sft"]["policy_version"] != branch["selected"]):
        raise ValueError("SFT selection and training record disagree")
    verify_checkpoint(selection["models"]["sft"])
    result["hashes"]["selection.json"] = digest(RUN / "selection.json")
    counts = protocol["config"]["panels"]["final"]
    seen = defaultdict(set)
    scores = {task: {"base": set(), "sft": set()} for task in counts}
    # 两侧必须使用同一道题、同一版提示及相同的采样条件，逐条重算而不信任汇总分。
    for i, panel in enumerate(protocol["final_batches"]):
        inputs = read_rows(RUN / "panels" / (panel + ".jsonl"))
        task = inputs[0]["task_type"]
        for row in inputs:
            if row["id"] in seen[task] or row["task_type"] != task:
                raise ValueError("Invalid evaluation panel")
            seen[task].add(row["id"])
        for name in ("base", "sft"):
            folder, _ = completed_job(RUN, state, f"{panel}_{name}")
            version = "base" if name == "base" else selection["models"]["sft"]["policy_version"]
            for src, row in zip(inputs, read_rows(folder / "rows.jsonl"), strict=True):
                if (src["id"] != row["sample_id"] or src["answer"] != row["expected_answer"]
                        or task != row["task_type"] or row["prompt"] != src["prompt"]
                        or row["seed"] != protocol["config"]["seed"] + i
                        or row["source_split"] != "validation" or row["variant"] != "original"
                        or row["thinking_enabled"] != protocol["config"]["evaluation"]["enable_thinking"]
                        or any(row[k] != protocol["config"]["evaluation"][k] for k in ("temperature", "top_p", "top_k"))
                        or row["finish_reason"] not in ("stop", "length")
                        or row["truncated"] != (row["finish_reason"] == "length")
                        or row["policy_version"] != version or row["original_prompt"] != src["prompt"]):
                    raise ValueError("Mismatched paired evidence")
                if score_completion(row, vars(scoring))["correct"]:
                    scores[task][name].add(src["id"])
    for task, groups in scores.items():
        if len(seen[task]) != counts[task]:
            raise ValueError("Unexpected evaluation size")
        for name, correct in groups.items():
            if sorted(correct) != sorted(report["correct_ids"][task][name]):
                raise ValueError("Correct IDs differ from raw responses")
    changes, decision = compare(scores, SETTINGS["gates"]["quality"])
    return save_decision(dict(result, changes=changes, decision=decision))
