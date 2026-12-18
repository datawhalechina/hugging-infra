"""Training rounds, development-set selection, and verified checkpoint handoff."""

from __future__ import annotations

import json
import os
import shutil
import time
from hashlib import sha256
from pathlib import Path

from utils.course_protocol import check_model, check_protocol, digest, read, read_rows
from utils.course_run import Experiment, gpu_memory
from utils.course_worker import artifact_fingerprint
from utils.teaching_evaluation import tune_key

sha = digest
SCHEMA = "qwen3-teaching/v2"


def checkpoint_args(cp):
    return (
        {"adapter": cp["adapter_path"], "policy_version": cp["policy_version"]}
        if cp
        else {"adapter": None, "policy_version": "base"}
    )


def verify_checkpoint(cp):
    if (
        artifact_fingerprint(cp["adapter_path"]) != cp["weights"]
        or sha(Path(cp["trainer_state"])) != cp["trainer_state_sha256"]
        or (cp["value_head"] and sha(Path(cp["value_head"])) != cp["value_head_sha256"])
    ):
        raise ValueError(f"Checkpoint changed: {cp['policy_version']}")


def completed_job(run, state, key):
    record = state["jobs"].get(key)
    if not record or record["guard"]["status"] != "completed":
        return None
    folder = Path(record["output"])
    if folder.parent != run / "jobs" or digest(folder / "result.json") != record["result_sha256"]:
        raise ValueError(f"Job result changed: {key}")
    result = read(folder / "result.json")
    if "rows_sha256" in result and sha(folder / "rows.jsonl") != result["rows_sha256"]:
        raise ValueError(f"Job responses changed: {key}")
    return folder, result


class WindowEnded(Exception):
    """The next invocation resumes from the last complete job."""


class TeachingExperiment(Experiment):
    """Reuse the course worker, process ownership, memory guard and atomic job ledger."""

    def __init__(self, args):
        self.args, self.run = args, args.run_dir
        self.protocol = checked(self.run, args.config)
        self.c = self.protocol["config"]
        if self.c["schema"] != SCHEMA:
            raise ValueError("Expected a teaching v2 registration")
        if os.name != "nt" or "5090" not in gpu_memory(args.gpu)["name"]:
            raise ValueError("This teaching protocol runs on the Windows RTX 5090")
        check_model(args.model, self.protocol["base_files"])
        self.state_path = self.run / "state.json"
        self.state = read(self.state_path) if self.state_path.exists() else {"jobs": {}, "methods": {}}
        identity = {
            k: os.path.relpath(getattr(args, k)) for k in ("model", "inference_python", "training_python")
        }
        identity.update(gpu=args.gpu, protocol_sha256=digest(self.run / "protocol.json"))
        if self.state.setdefault("execution", identity) != identity:
            raise ValueError("Registered source, model path or interpreter changed")
        self.stage_deadline = time.time() + args.hours * 3600
        self.state.setdefault("windows", []).append(
            dict(start=time.time(), deadline=self.stage_deadline)
        )
        self.persist()

    def submit(self, key, kind, **options):
        old = self.state["jobs"].get(key, {})
        status = old.get("guard", {}).get("status")
        if status == "running":
            guard = Path(old["output"]) / "guard.json"
            if guard.exists():
                old["guard"] = read(guard)
                status = old["guard"]["status"]
                result_path = Path(old["output"]) / "result.json"
                if result_path.exists():
                    old["result_sha256"] = digest(result_path)
                self.persist()
        if status == "budget_exhausted":
            self.state.setdefault("attempt_history", []).append(dict(job=key, **old))
            del self.state["jobs"][key]  # Original attempt directory is retained by Experiment.job.
            self.persist()
        result = self.job(key, kind, **options)
        if result is None:
            status = self.state["jobs"].get(key, {}).get("guard", {}).get("status")
            if status in (None, "budget_exhausted") and not self.state.get("guard_abort"):
                raise WindowEnded(key)
            raise RuntimeError(f"{key} stopped with {status}: see its worker and guard logs")
        folder, result = completed_job(self.run, self.state, key)
        desc = read(folder / "job.json")
        for field, value in options.items():
            if desc.get(field) != value:
                raise ValueError(f"Job lineage changed for {key}: {field}")
        if result.get("checkpoint"):
            verify_checkpoint(result["checkpoint"])
        return result, folder

    def rollout(self, key, panel, parent, candidates, seed, method, cap=None):
        signal, paths = {}, []
        seconds = 0.0
        for i, name in enumerate(self.protocol["rollout_batches"][panel]):
            batch_key = f"{key}_batch{i + 1:02}"
            result, folder = self.submit(
                batch_key,
                "rollout",
                panel=str(self.run / "panels" / f"{name}.jsonl"),
                method=method,
                seed=seed * 100 + i,
                candidates=candidates,
                cap=cap,
                variant="original",
                **checkpoint_args(parent),
            )
            paths.append(folder / "rows.jsonl")
            seconds += self.state["jobs"][batch_key]["guard"]["wall_seconds"]
            for task, counts in result["signal"].items():
                total = signal.setdefault(task, {})
                for field, count in counts.items():
                    total[field] = total.get(field, 0) + count
        bank = self.run / "rollouts" / f"{key}.jsonl"
        bank.parent.mkdir(exist_ok=True)
        tmp = bank.with_suffix(".tmp")
        with tmp.open("wb") as out:
            for path in paths:
                with path.open("rb") as source:
                    shutil.copyfileobj(source, out)
        tmp.replace(bank)
        return bank, signal, seconds

    def evaluate(self, key, panel, cp, variant, seed):
        if cp:
            verify_checkpoint(cp)
        return self.submit(
            key,
            "evaluation",
            panel=str(self.run / "panels" / f"{panel}.jsonl"),
            variant=variant,
            seed=seed,
            **checkpoint_args(cp),
        )[0]

    def fit(self, method, seed, k, incumbent, sft=None, **inputs):
        key = f"{method}_{seed}_{k}"
        start = incumbent or sft
        result, _ = self.submit(
            key,
            "training",
            method=method,
            seed=seed + k,
            round=k,
            trainer_state=incumbent["trainer_state"] if incumbent else None,
            value_head=incumbent["value_head"] if incumbent else None,
            sft_adapter=sft["adapter_path"] if sft else None,
            **checkpoint_args(start),
            **inputs,
        )
        if result["status"] in ("no_preference_signal", "no_group_signal"):
            return None
        if result["status"] != "completed" or not result.get("optimizer_steps"):
            raise ValueError(f"Unexpected training outcome for {key}")
        cp = result["checkpoint"]
        if cp["parent_policy_version"] != checkpoint_args(start)["policy_version"] or cp[
            "sft_reference"
        ] != (sft["adapter_path"] if sft else None):
            raise ValueError(f"Wrong training parent for {key}")
        measured = self.evaluate(key + "_tune", "tune", cp, "original", self.c["seed"])
        if self.c.get("course_revision") in ("06b_v2", "06b_v3"):
            from utils.course_06b_v2 import dev_quality

            folder, _ = completed_job(self.run, self.state, key + "_tune")
            rows = read_rows(folder / "rows.jsonl")
            dev_quality(measured["metrics"], rows)
            if self.c["course_revision"] == "06b_v3":
                gravity = [r for r in rows if r["task_type"] == "gravity"]
                measured["metrics"]["gravity"].update(
                    correct_ids=[r["sample_id"] for r in gravity if r["correct"]],
                    lengths={r["sample_id"]: len(r["completion_token_ids"]) for r in gravity},
                )
        eq = measured["metrics"]["equation_numeric"]
        eq["public_rules"] = measured["equation_strata"]
        unique = eq["public_rules"].get("unique")
        eq["unique_development_milestone"] = (
            (unique["correct"] / unique["n"] >= self.c["targets"]["unique_equation_milestone"])
            if unique
            else None
        )
        return cp, measured["metrics"]

    def select_branch(self, method, seed, sft=None, sft_metrics=None):
        self.stage_name = method
        best_key, best, current = None, None, None
        history = []
        online = method in ("ppo", "grpo")
        schedule = self.c["online"] if online else self.c[method]
        shared = self.c["online"]
        dpo = self.c["dpo"]
        tokens, wall = 0, 0.0
        first = shared["readiness_batches"] if online else 1
        solver_dpo = method == "dpo" and dpo.get("preference_source") == "solver"
        if solver_dpo:
            bank = self.run / "preferences" / f"dpo_{seed}.jsonl"
            coverage = read(self.run / "preferences" / f"coverage_{seed}.json")
            signal = {"source": "gravity_solver", "eligible_prompts": coverage["eligible_prompts"]}
        elif method == "dpo":
            bank, signal, wall = self.rollout(
                f"dpo_{seed}_bank",
                f"dpo_{seed}",
                sft,
                dpo["candidates"],
                seed,
                method,
                dpo["rollout_cap"],
            )
            tokens = signal["gravity"]["generated_tokens"]
        for k in range(first, schedule["max_rounds"] + 1):
            if method == "sft":
                part = f"_part{k}" if "steps_per_round" in schedule else ""
                inputs = {"panel": str(self.run / "panels" / f"sft_{seed}{part}.jsonl")}
            elif solver_dpo:
                inputs = {"preference_bank": str(bank)}
            elif method == "dpo":
                inputs = {"rollout": str(bank), "rollout_policy_version": sft["policy_version"]}
            else:
                # Until the first actual update both algorithms can reuse exact SFT behavior samples.
                label = method if current else "sft"
                panel = f"readiness_{seed}" if k == first else f"online_{seed}_{k}"
                bank, signal, seconds = self.rollout(
                    f"online_{label}_{seed}_{k}",
                    panel,
                    current or sft,
                    shared["candidates"],
                    seed + k,
                    method if current else "sft",
                    cap=shared.get("rollout_cap"),
                )
                wall += seconds
                tokens += sum(t["generated_tokens"] for t in signal.values())
                if k == first:
                    ok = all(signal[t]["correct"] > 0 for t in shared["tasks"]) and (
                        method == "ppo"
                        or (
                            any(s["mixed"] for s in signal.values())
                            and all(
                                s["mixed"] or s["all_correct"] == s["groups"] for s in signal.values()
                            )
                        )
                    )
                    if self.c.get("course_revision") in ("06b_v2", "06b_v3"):
                        eq = signal["equation_numeric"]
                        ok = eq["reward_positive"] > 0 and (method == "ppo" or eq["reward_mixed"] > 0)
                    if not ok:
                        history.append(
                            {
                                "round": k,
                                "status": "insufficient_train_signal",
                                "signal": signal,
                                "rollout_tokens": tokens,
                                "wall_seconds": wall,
                            }
                        )
                        break
                inputs = {"rollout": str(bank)}
            fitted = self.fit(method, seed, k, current, sft, **inputs)
            job_key = f"{method}_{seed}_{k}"
            wall += self.state["jobs"][job_key]["guard"]["wall_seconds"]
            spent = dict(rollout_tokens=tokens, wall_seconds=wall)
            if solver_dpo:
                spent["preferences"] = signal
            if not fitted:
                history.append(
                    {
                        "round": k,
                        "status": "no_preference_signal" if method == "dpo" else "no_group_signal",
                        "signal": signal,
                        **spent,
                    }
                )
                if method == "dpo":
                    break
                continue
            current, measurements = fitted
            wall += self.state["jobs"][job_key + "_tune"]["guard"]["wall_seconds"]
            spent["wall_seconds"] = wall
            score = tune_key(method, measurements, sft_metrics, self.c)
            history.append(
                {
                    "round": k,
                    "policy_version": current["policy_version"],
                    "tune": measurements,
                    "selection_key": score,
                    **spent,
                }
            )
            if online:
                history[-1]["signal"] = signal
            if score is not None and (best_key is None or score > best_key):
                best_key, best = score, (current, measurements)
        self.state["methods"][f"{method}_{seed}"] = {
            "history": history,
            "selected": best[0]["policy_version"] if best else None,
        }
        if not best:
            self.state["methods"][f"{method}_{seed}"]["status"] = history[-1].get(
                "status", "no_eligible_tune"
            )
        elif self.c.get("model_id"):
            if self.c.get("course_revision") in ("06b_v2", "06b_v3") and method != "sft":
                target = "gravity" if method == "dpo" else "equation_numeric"
                candidate, parent = best[1][target], sft_metrics[target]
                improved = (
                    candidate["mean_output_tokens"] < parent["mean_output_tokens"]
                    if method == "dpo"
                    else candidate["correct"] > parent["correct"]
                )
                self.state["methods"][f"{method}_{seed}"]["preferred_on_dev"] = (
                    best[0]["policy_version"] if improved else sft["policy_version"]
                )
            cp = best[0]
            probe, _ = self.submit(
                f"{method}_{seed}_reload",
                "reload",
                method=method,
                value_head=cp.get("value_head"),
                **checkpoint_args(cp),
            )
            if (
                probe["policy_fingerprint"] != cp["weights"]
                or probe["status"] != "completed"
                or (method == "ppo" and not probe["value_head_reloaded"])
            ):
                raise ValueError(f"Failed reload for {method}_{seed}")
            self.state["methods"][f"{method}_{seed}"]["reload"] = probe
        self.persist()
        return best


def checked(run, config):
    protocol = check_protocol(run, config)
    if protocol["schema"] != SCHEMA or protocol["config"] != read(config):
        raise ValueError("Teaching configuration differs from the registered source")
    return protocol


def selection_digest(snapshot):
    return sha256(json.dumps(snapshot, sort_keys=True).encode()).hexdigest()
