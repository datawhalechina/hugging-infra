import contextlib
import json
import os
import subprocess
import time
from pathlib import Path

from utils.course_protocol import digest, read, write
from utils.worker_process import owned_worker


@contextlib.contextmanager
def live_lock(target, filename="live_stage.lock"):
    with (Path(target) / filename).open("a+") as f:
        if os.name == "nt":
            import msvcrt

            f.seek(0)
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError("Another live stage holds the run lock") from exc
        else:
            import fcntl

            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("Another live stage holds the run lock") from exc
        # Closing the descriptor releases the OS lock, including after a failed stage.
        yield


def gpu_memory(gpu):
    out = subprocess.check_output(
        ["nvidia-smi", "-i", gpu, "--query-gpu=memory.used,uuid,name", "--format=csv,noheader,nounits"],
        text=True,
        timeout=10,
    )
    fields = out.strip().split(",")
    return {
        "used_bytes": int(fields[0].strip()) * 2**20,
        "uuid": fields[1].strip(),
        "name": ",".join(fields[2:]).strip(),
    }


def idle_device(gpu):
    info = gpu_memory(gpu)
    # WDDM reports desktop graphics processes through the compute-apps query.
    # They own no CUDA allocation and appear as N/A in nvidia-smi, so a low
    # baseline allocation is the reliable idle signal on the Windows 5090.
    if os.name == "nt" and info["used_bytes"] <= 256 * 2**20:
        return info
    processes = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
        text=True,
        timeout=10,
    )
    active = [line for line in processes.splitlines() if info["uuid"] in line]
    if active:
        raise RuntimeError(f"GPU already has compute processes: {active}; use an idle device")
    return info


def guard_job(command, output, gpu, c, deadline):
    """Guard only our process group. Sampling is not a proof of a continuous bound."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    before = idle_device(gpu)
    if before["used_bytes"] >= c["device_limit_bytes"]:
        raise RuntimeError("Device baseline already above limit")
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=gpu,
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        MPLBACKEND="Agg",
    )
    started = time.time()
    reason = None
    peak = before["used_bytes"]
    samples = 0
    process = None
    try:
        with (
            (output / "worker.log").open("w", encoding="utf-8") as log,
            (output / "device_memory.jsonl").open("w", encoding="utf-8") as telemetry,
        ):
            with owned_worker(
                command, env=env, stdout=log, stderr=subprocess.STDOUT
            ) as process:
                while True:
                    try:
                        reading = gpu_memory(gpu)
                        now = time.time()
                        peak = max(peak, reading["used_bytes"])
                        samples += 1
                        telemetry.write(
                            json.dumps(
                                {"elapsed_seconds": now - started, "used_bytes": reading["used_bytes"]}
                            )
                            + "\n"
                        )
                        telemetry.flush()
                    except Exception as exc:
                        reason = "failed_memory_monitor"
                        write(output / "monitor_error.json", {"error": repr(exc)})
                        break
                    if peak >= c["device_limit_bytes"]:
                        reason = "memory_limit_exceeded"
                        break
                    if now >= deadline:
                        reason = "budget_exhausted"
                        break
                    if process.poll() is not None:
                        break
                    time.sleep(c["poll_seconds"])
    except BaseException:
        reason = "interrupted"
        raise
    finally:
        report = {
            "status": reason or ("completed" if process.returncode == 0 else "worker_failed"),
            "returncode": process.returncode if process else None,
            "wall_seconds": time.time() - started,
            "started_at_unix": started,
            "device_peak_sampled_bytes": peak,
            "memory_limit_bytes": c["device_limit_bytes"],
            "memory_check": "sampled_pass" if peak < c["device_limit_bytes"] and samples else "failed",
            "samples": samples,
            "poll_seconds": c["poll_seconds"],
            "device": before,
            "scope": "entire selected GPU, including CUDA context and reserved KV; sub-poll transient peaks unverified",
        }
        write(output / "guard.json", report)
    return report


class Experiment:
    def persist(self):
        write(self.state_path, self.state)

    def job(self, key, kind, **options):
        record = self.state["jobs"].get(key)
        if record and record["guard"]["status"] == "running":
            path = Path(record["output"]) / "guard.json"
            record["guard"] = read(path) if path.exists() else {"status": "interrupted"}
            result_path = Path(record["output"]) / "result.json"
            if result_path.exists():
                record["result_sha256"] = digest(result_path)
        if record and record["guard"]["status"] == "completed":
            result = read(Path(record["output"]) / "result.json")
            if record.get("result_sha256") != digest(Path(record["output"]) / "result.json"):
                raise ValueError(f"Result changed: {key}")
            return result
        if self.state.get("guard_abort"):
            self.state.setdefault("not_run", {})[key] = "experiment_aborted_by_memory_guard"
            self.persist()
            return None
        if time.time() + 15 >= self.stage_deadline:
            self.state.setdefault("not_run", {})[key] = "budget_exhausted"
            self.persist()
            return None
        if record and record["guard"]["status"] != "interrupted":
            # Failed attempts are explicit; a resume must not quietly hide OOM/limit violations.
            return None
        attempt = (record.get("attempt", 0) + 1) if record else 1
        if record:
            self.state.setdefault("attempt_history", []).append({"job": key, **record})
            self.persist()
        output = self.run / "jobs" / f"{key}_attempt{attempt}"
        while output.exists():
            attempt += 1
            output = self.run / "jobs" / f"{key}_attempt{attempt}"
        job = {
            "kind": kind,
            "run": str(self.run),
            "output": str(output),
            "model": str(self.args.model),
            "seed": self.c["seed"] + options.get("round", 0),
            "policy_version": "base",
            "variant": "original",
            **options,
        }
        for key_path in ("adapter", "sft_adapter"):
            if job.get(key_path):
                from utils.course_worker import artifact_fingerprint

                job[key_path + "_fingerprint"] = artifact_fingerprint(job[key_path])
                if not job[key_path + "_fingerprint"]:
                    raise ValueError("Missing adapter artifacts")
        job["input_hashes"] = {
            k: digest(job[k])
            for k in ("panel", "rollout", "preference_bank", "trainer_state", "value_head")
            if job.get(k)
        }
        write(output / "job.json", job)
        python = (
            self.args.inference_python
            if kind in ("evaluation", "rollout")
            else self.args.training_python
        )
        print(
            f"START {key} ({max(0, int(self.stage_deadline - time.time()))} seconds left in {self.stage_name})",
            flush=True,
        )
        self.state["jobs"][key] = {
            "output": str(output),
            "guard": {"status": "running"},
            "stage": self.stage_name,
            "attempt": attempt,
        }
        self.persist()
        try:
            guard = guard_job(
                [str(python), "-m", "utils.course_worker", "--job", str(output / "job.json")],
                output,
                self.args.gpu,
                self.c,
                self.stage_deadline,
            )
        except BaseException:
            path = output / "guard.json"
            self.state["jobs"][key]["guard"] = read(path) if path.exists() else {"status": "interrupted"}
            self.persist()
            raise
        record = {"output": str(output), "guard": guard, "stage": self.stage_name, "attempt": attempt}
        if (output / "result.json").exists():
            record["result_sha256"] = digest(output / "result.json")
        self.state["jobs"][key] = record
        self.persist()
        if guard["status"] in ("memory_limit_exceeded", "failed_memory_monitor"):
            self.state["guard_abort"] = {"job": key, "status": guard["status"]}
            self.persist()
        print(
            f"END {key}: {guard['status']}, peak {guard['device_peak_sampled_bytes'] / 2**30:.2f} GiB",
            flush=True,
        )
        if guard["status"] == "completed":
            return read(output / "result.json")
        return None
