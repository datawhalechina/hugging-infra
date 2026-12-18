"""Process-tree ownership for bounded experiment workers on Windows and POSIX."""

import contextlib
import os
import signal
import subprocess
import sys
import uuid


@contextlib.contextmanager
def owned_worker(command, **kwargs):
    if os.name != "nt":
        process = subprocess.Popen(command, start_new_session=True, **kwargs)
        try:
            yield process
        finally:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=5)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                pass
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
        return

    import win32job

    name = "QwenWorker-" + uuid.uuid4().hex
    job = win32job.CreateJobObject(None, name)
    process = None
    try:
        limits = win32job.QueryInformationJobObject(job, win32job.JobObjectExtendedLimitInformation)
        limits["BasicLimitInformation"]["LimitFlags"] |= win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        win32job.SetInformationJobObject(job, win32job.JobObjectExtendedLimitInformation, limits)
        # Join the job before starting the actual worker, so its children inherit membership.
        process = subprocess.Popen(
            [sys.executable, "-m", "utils.worker_process", name, *command], **kwargs
        )
        yield process
    finally:
        job.Close()
        if process is not None:
            process.wait(timeout=10)


if __name__ == "__main__":
    import win32api
    import win32job

    job = win32job.OpenJobObject(win32job.JOB_OBJECT_ASSIGN_PROCESS, False, sys.argv[1])
    win32job.AssignProcessToJobObject(job, win32api.GetCurrentProcess())
    job.Close()
    sys.exit(subprocess.call(sys.argv[2:]))
