"""Frozen input preparation and evaluation shared by both Qwen3 projects."""

import os
import statistics
import tempfile
from collections import Counter
from pathlib import Path

from utils import SHARED
from utils.settings import MANIFEST, MODEL, SETTINGS
from utils.course_preview import run_preview
from utils.course_protocol import (
    ROOT,
    TASKS,
    TASKSET,
    check_model,
    check_protocol,
    csv_rows,
    digest,
    read,
    read_rows,
    write,
    write_rows,
)
from utils.gravity_evaluation import contrast, evaluate_pools, summarize
from utils.teaching_evaluation import compression_pairs, equation_qualified
from utils.teaching_run import TeachingExperiment, checkpoint_args, verify_checkpoint

CONFIG = ROOT / "configs/course.json"
BASE_CHECKSUMS = ROOT / "configs/base_checksums.json"
DEFAULT_MODEL = MODEL
PANEL = TASKSET / "panels"


def check_data():
    """先验文件字节，再查样本来源。哈希相符并不能替代题号与题面隔离。"""
    from utils import prompts, solvers
    from utils.course_06b_sft import schedule
    from utils.course_format_dpo import pair_inputs

    c = read(CONFIG)
    manifest = read(MANIFEST)
    if len(manifest) != 15:
        raise ValueError("Expected the complete 15-file course manifest")
    for name, h in manifest.items():
        if digest(TASKSET / name) != h:
            raise ValueError(f"Data checksum mismatch: {name}")
    splits = [csv_rows(k) for k in ("train", "validation", "holdout_test")]
    all_ids = [r["id"] for group in splits for r in group]
    if len(set(all_ids)) != len(all_ids) or list(map(len, splits)) != [3123, 391, 391]:
        raise ValueError("Unexpected split size or overlapping IDs")
    sft = read_rows(TASKSET / "sft.jsonl")
    dpo = read_rows(TASKSET / "dpo.jsonl")
    online = read_rows(TASKSET / "online.jsonl")
    train_ids = {r["id"] for r in splits[0]}
    # preview 用于提示对照，同时参与开发选点。只有 tune 的并集参与后续排重。
    panels = {}
    expected_sizes = {"preview": 24, "development": 48, "final": 181,
                      "gravity_confirmation": 40, "online_qualification": 40}
    by_id = {r["id"]: r for group in splits for r in group}
    for name, size in expected_sizes.items():
        rows = panels[name] = read_rows(PANEL / f"{name}.jsonl")
        split = "validation" if name in ("preview", "final") else "train"
        if len(rows) != size or any(
            row["split"] != split or row["id"] not in by_id
            or any(row[k] != by_id[row["id"]][k] for k in ("split", "task_type", "prompt", "answer"))
            for row in rows
        ):
            raise ValueError(f"Unexpected panel size or source: {name}")
    tune = read_rows(PANEL / "tune.jsonl")

    def identities(rows):
        # preview 另有诊断提示与示例编号，选点时只应匹配原题和答案。
        return Counter((r["id"], r["split"], r["task_type"], r["prompt"], r["answer"]) for r in rows)

    if identities(tune) != identities(panels["preview"] + panels["development"]):
        raise ValueError("Tune must contain exactly preview and development")
    if Counter(r["task_type"] for r in panels["final"]) != c["panels"]["final"]:
        raise ValueError("Unexpected final panel composition")
    held = tune + panels["final"] + panels["gravity_confirmation"] + panels["online_qualification"]
    used = {r["id"] for r in held}
    questions = {r["prompt"] for r in held + splits[1] + splits[2]}
    if len(used) != len(held):
        raise ValueError("Duplicate development or evaluation row")
    held_ids = used.copy()
    for bank, key in ((sft, "source_id"), (dpo[::2], "sample_id"), (online, "id")):
        unique = set()
        for row in bank:
            k = row[key]
            if (
                row.get("source_split", row.get("split")) != "train"
                or (row.get("parent_train_id") or k) not in train_ids
                or row.get("parent_train_id") in held_ids
                or k in used
                or row["prompt"] in questions
                or k in unique
            ):
                raise ValueError(f"Training data overlap or invalid source: {k}")
            unique.add(k)
            questions.add(row["prompt"])
        used.update(unique)
    pairs, audit = compression_pairs(dpo, c["dpo"])
    pair_inputs(pairs)
    if len(pairs) != 128 or audit["proof_passed"] != 256 or len(dpo) != 256:
        raise ValueError("DPO pair validation failed")
    if len(online) != c["online"]["max_rounds"] * c["online"]["prompts_per_task"]:
        raise ValueError("Unexpected online dataset size")
    for r in online:
        v = solvers.audit_equation_agreement(r["prompt"])
        if not v["passed"] or set(v["verifier"]["query_outputs"]) != {r["answer"]}:
            raise ValueError(r["id"])
    for r in panels["preview"]:
        # 与第 02 章一致：只给构造器公开字段，不能靠参考答案挑选示例。
        variants, meta = prompts.build_prompt_variants({k: r[k] for k in ("id", "task_type", "prompt")})
        selected = meta["few_shot_ids"]
        if (
            variants.pop("P0") != r["prompt"]
            or variants != r["diagnostic_prompts"]
            or meta["few_shot_ids"] != r["few_shot_ids"]
            or len(selected) != 2 or len(set(selected)) != 2
            or not set(selected) <= train_ids - held_ids
        ):
            raise ValueError("Changed prompt comparison")
    for k, group in enumerate(batches(sft, c["sft"]["max_rounds"]), 1):
        schedule(group, c["sft"], c["training_seeds"][0] + k)
    return dict(
        splits=list(map(len, splits)),
        teachers=dict(Counter(r["task_type"] for r in sft)),
        synthetic=sum(bool(r.get("parent_train_id")) for r in sft),
        pairs=len(pairs),
        online=len(online),
        compact_median=statistics.median(len(p["chosen"]["completion_token_ids"]) for p in pairs),
    )


def batches(rows, n):
    width, rem = divmod(len(rows), n)
    if rem or not width:
        raise ValueError("Incomplete batches")
    for i in range(0, len(rows), width):
        yield rows[i : i + width]


def prepare(run):
    """在同一文件系统的临时目录完成登记，再整体改名，避免把半份题单当作可恢复实验。"""
    from utils.prompts import TASK_PRIOR_TEXT

    c = read(CONFIG)
    (seed,) = c["training_seeds"]
    stats = check_data()
    if run.exists():
        raise FileExistsError(run)
    run.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=run.parent) as td:
        out = Path(td) / "registered"

        def panel(name, rows):
            write_rows(out / f"panels/{name}.jsonl", rows)

        write(out / "public_priors.json", TASK_PRIOR_TEXT)
        for name in ("preview", "tune", "gravity_confirmation", "online_qualification"):
            panel(name, read_rows(PANEL / f"{name}.jsonl"))
        final = read_rows(PANEL / "final.jsonl")
        names = []
        width = c["inference_batch_size"]
        for task in TASKS:
            group = [r for r in final if r["task_type"] == task]
            for i in range(0, len(group), width):
                key = f"final_{task}_{1 + i // width:02}"
                panel(key, group[i : i + width])
                names.append(key)
        for name in ("tune", "final"):
            rows = [r for r in read_rows(PANEL / f"{name}.jsonl") if r["task_type"] == "gravity"]
            panel(name + "_pool", rows)
        for k, g in enumerate(batches(read_rows(TASKSET / "sft.jsonl"), c["sft"]["max_rounds"]), 1):
            panel(f"sft_{seed}_part{k}", g)
        write_rows(out / f"preferences/dpo_{seed}.jsonl", read_rows(TASKSET / "dpo.jsonl"))
        write(
            out / f"preferences/coverage_{seed}.json",
            dict(eligible_prompts=stats["pairs"], median_compact_tokens=stats["compact_median"]),
        )
        online = {}
        for k, g in enumerate(
            batches(read_rows(TASKSET / "online.jsonl"), c["online"]["max_rounds"]), 1
        ):
            name = f"readiness_{seed}" if k == 1 else f"online_{seed}_{k}"
            online[name] = [name + "_batch01"]
            panel(online[name][0], g)
        files = {p.relative_to(out).as_posix(): digest(p) for p in out.rglob("*") if p.is_file()}
        sources = {
            os.path.relpath(p, ROOT).replace(os.sep, "/"): digest(p)
            for directory in (ROOT / "utils", SHARED) for p in directory.glob("*.py")
        }
        base = read(BASE_CHECKSUMS)
        write(
            out / "protocol.json",
            dict(
                config=c,
                project=SETTINGS,
                manifest_sha256=digest(MANIFEST),
                schema=c["schema"],
                config_sha256=digest(CONFIG),
                sources=sources,
                frozen_files=files,
                base_files=base,
                final_batches=names,
                rollout_batches=online,
                split_sha256={
                    n: digest(TASKSET / f"splits/{n}.csv")
                    for n in ("train", "validation", "holdout_test")
                },
                traces_sha256=digest(TASKSET / "real_train_traces.jsonl"),
            ),
        )
        out.rename(run)
    check_protocol(run, CONFIG)
    return stats


class Course(TeachingExperiment):
    def samples(self, name, panel, policy, seed, k=1):
        if policy:
            verify_checkpoint(policy)
        _, folder = self.submit(
            name,
            "evaluation",
            panel=str(self.run / f"panels/{panel}.jsonl"),
            candidates=k,
            seed=seed,
            **checkpoint_args(policy),
        )
        return read_rows(folder / "rows.jsonl")

    def pool(self, phase, parent, models):
        opts = self.c["dpo_filter"]
        offset = (
            0
            if phase == "tune"
            else next(
                i for i, p in enumerate(self.protocol["final_batches"]) if p.startswith("final_gravity")
            )
        )
        seed = self.c["seed"] + offset + opts["pool_seed_offset"]
        pools = {
            name: self.samples(
                f"{phase}_pool_{name}", phase + "_pool", models[name], seed, opts["candidates"]
            )
            for name in ("dpo", "sft")
        }
        return evaluate_pools(parent, pools, self.c)

    def execute(self):
        """只按开发集选点，先冻结选择，再读取最终题。各分支从同一 SFT 出发。"""
        (seed,) = self.c["training_seeds"]
        run_preview(self)
        sft = self.select_branch("sft", seed)
        if not sft:
            return {"status": "gravity_floor_failed"}
        models = {"sft": sft[0]}
        prefix = f"sft_{seed}"
        confirm = self.evaluate(
            prefix + "_gravity_confirmation", "gravity_confirmation", sft[0], "original", self.c["seed"]
        )
        qual = self.evaluate(
            prefix + "_online_qualification", "online_qualification", sft[0], "original", self.c["seed"]
        )
        ready = equation_qualified(qual["metrics"]["equation_numeric"])
        coverage = read(self.run / f"preferences/coverage_{seed}.json")
        flags = {"single": False, "pool": False}
        tune = {}
        if sft[1]["gravity"]["mean_correct_output_tokens"] > coverage["median_compact_tokens"]:
            self.stage_name = "dpo"
            result, _ = self.submit(
                "dpo",
                "training",
                method="dpo",
                round=1,
                seed=seed + 1,
                sft_adapter=sft[0]["adapter_path"],
                **checkpoint_args(sft[0]),
                preference_bank=str(self.run / f"preferences/dpo_{seed}.jsonl"),
            )
            cp = models["dpo"] = result["checkpoint"]
            self.submit("dpo_reload", "reload", method="dpo", **checkpoint_args(cp))
            baseline = self.samples("tune_sft", "tune_pool", sft[0], self.c["seed"])
            dpo = self.samples("tune_dpo", "tune_pool", cp, self.c["seed"])
            tune["single"] = contrast(summarize(baseline), summarize(dpo), self.c)
            tune["pool"] = self.pool("tune", baseline, models)
            flags = dict(single=tune["single"]["eligible"], pool=tune["pool"]["vs_parent"]["eligible"])
        if ready:
            for method in ("ppo", "grpo"):
                best = self.select_branch(method, seed, *sft)
                if best:
                    models[method] = best[0]
        selection = dict(models=models, eligible=flags, protocol=digest(self.run / "protocol.json"))
        # 恢复时不允许用已经看过的最终成绩更换检查点或改变 DPO 筛选路径。
        if (self.run / "selection.json").exists() and read(self.run / "selection.json") != selection:
            raise ValueError("Selection changed on resume")
        write(self.run / "selection.json", selection)
        self.stage_name = "final"
        scores = {}
        gravity = []
        single = []
        for i, panel in enumerate(self.protocol["final_batches"]):
            task = panel[6:-3]
            for name, cp in {"base": None, **models}.items():
                if name in ("grpo", "ppo") and task != "equation_numeric":
                    continue
                if name == "dpo" and (task != "gravity" or not flags["single"]):
                    continue
                group = self.samples(f"{panel}_{name}", panel, cp, self.c["seed"] + i)
                scores.setdefault(task, {}).setdefault(name, []).extend(
                    r["sample_id"] for r in group if r["correct"]
                )
                if task == "gravity" and name == "sft":
                    gravity.extend(group)
                if name == "dpo":
                    single.extend(group)
        report = dict(
            status="completed",
            correct_ids=scores,
            dpo_tune=tune,
            dpo_eligible=flags,
            equation_qualified=ready,
            gravity_confirmation=confirm["metrics"]["gravity"],
        )
        if flags["single"]:
            report["single"] = contrast(summarize(gravity), summarize(single), self.c)
        if flags["pool"]:
            report["pool"] = self.pool("final", gravity, models)
        return report


if __name__ == "__main__":
    from utils.practice import main

    main()
