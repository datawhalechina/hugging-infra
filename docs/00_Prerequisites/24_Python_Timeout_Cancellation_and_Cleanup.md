# 24. Python Timeout Cancellation and Cleanup | 超时、取消与资源清理

**难度：** Easy | **环境：** CPU（Python标准库） | **标签：** `超时`、`取消`、`资源清理` | **目标人群：** 掌握函数与容器

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/00_Prerequisites/24_Python_Timeout_Cancellation_and_Cleanup.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## 本节导读

主程序提示“等待超时”以后，后台任务可能仍在运行，临时文件也可能仍被使用。停止等待、取消排队任务和确认任务退出，是三个不同的动作。

本节先用线程间的停止信号安排退出，再对照独立子进程的正常、失败和超时。学完后可以按任务状态选择取消或停止方式，并在确认子进程结束后释放它使用的临时资源。

**关键词：** 等待超时、排队取消、协作停止、进程退出、资源清理

![排队Future、运行线程和自建子进程的退出方式分支](../public/00_Prerequisites/24_concurrency_mechanism.svg)

## 运行环境

Python 3.10及以上，仅使用标准库。按单元顺序运行；线程通过停止信号退出，子进程由当前Python解释器创建，临时目录由父进程管理。

## 前置阅读

- [23 任务分发与结果收集](./23_Python_Task_Submission_and_Results.md)：理解Future结果读取、任务身份与逐项异常，再处理尚未结束的任务。


```python
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from pathlib import Path
from threading import Event

```

## Q1：等待结果超时，任务停止了吗？

向线程执行器提交函数后，得到的Future保存调用状态，result读取最终结果。它的timeout参数限制本次等待时长，超时会抛出TimeoutError，而工作函数可能仍在运行。

Event是线程间的信号对象：set发出信号，wait等待信号。下面先等started确认工作函数已开始，再观察result超时；最后设置stop，让工作函数主动结束。这称为协作停止。
### Q1 验证：超时后仍运行与协作停止

```python
def wait_for_stop(started, stop):
    """报告启动后有界等待停止信号，返回停止原因。"""
    started.set()
    return "stopped" if stop.wait(timeout=5) else "deadline"


started, stop = Event(), Event()
with ThreadPoolExecutor(max_workers=1) as pool:
    job = pool.submit(wait_for_stop, started, stop)
    try:
        assert started.wait(timeout=2)
        try:
            job.result(timeout=0.01)
        except TimeoutError:
            assert not job.done()
        else:
            raise AssertionError("没有停止信号时应仍在等待")
        assert job.cancel() is False  # 已运行的线程不能靠Future.cancel停止。
    finally:
        stop.set()
    assert job.result(timeout=2) == "stopped"
print("PASS：等待超时与任务退出分开，停止信号使运行中的任务结束。")

```

## Q2：排队任务与运行中任务能用同一种方式取消吗？

worker指执行器中实际运行任务的工作线程。本例只有一个worker，先让它等待stop信号，再提交第二个任务，第二个就只能排队。对排队任务调用cancel可以阻止它开始，touched信号用于检查它是否真的执行过。

已运行的任务继续使用Q1的stop信号退出。两种动作分别验证：取消排队任务不触发touched；通知运行任务停止后，它返回stopped。
### Q2 验证：排队取消与运行中任务退出

```python
started, stop, touched = Event(), Event(), Event()
with ThreadPoolExecutor(max_workers=1) as pool:
    running = pool.submit(wait_for_stop, started, stop)
    try:
        assert started.wait(timeout=2)
        queued = pool.submit(touched.set)
        assert queued.cancel()
        assert queued.cancelled() and not touched.is_set()
    finally:
        stop.set()
    assert running.result(timeout=2) == "stopped"
assert not touched.is_set()
print("PASS：排队任务被取消；运行任务经停止信号退出。")

```

## Q3：独立子进程超时后，谁负责终止和清理？

Popen创建子进程，communicate读取输出并等待它结束。等待超时后，调用方在本例中对自己创建的进程调用kill，再次communicate等它退出并收齐输出；确认子进程结束后，父进程才离开临时目录作用域。慢任务中的sleep只用于保持子进程未完成，不用它安排线程间的先后关系。

返回状态exited表示进程已经退出，返回码再区分成功与失败；timed_out记录发生了超时终止。强制终止可能跳过子进程的finally，因此临时目录由父进程持有和清理；本例不创建孙进程。
### Q3 验证：正常、失败、超时与资源清理

```python
def run_with_deadline(script, timeout_s, directory):
    """只管理本次创建的子进程，退出后返回结果与退出状态。"""
    process = subprocess.Popen(
        [sys.executable, "-c", script], cwd=directory,
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True,
    )
    status = "exited"
    try:
        try:
            stdout, stderr = process.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            status = "timed_out"
            process.kill()
            stdout, stderr = process.communicate(timeout=5)
        return {"status": status, "returncode": process.returncode,
                "reaped": process.poll() is not None, "stdout": stdout, "stderr": stderr}
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate(timeout=5)


with tempfile.TemporaryDirectory(prefix="part00_deadline_") as directory:
    temporary_root = Path(directory)
    (temporary_root / "input.txt").write_text("temporary", encoding="utf-8")
    normal = run_with_deadline("print('done')", 10, directory)
    failed = run_with_deadline("raise ValueError('bad input')", 10, directory)
    slow = run_with_deadline("import time; time.sleep(60)", 0.2, directory)
    assert normal["status"] == "exited" and normal["returncode"] == 0
    assert failed["status"] == "exited" and failed["returncode"] != 0
    assert "ValueError" in failed["stderr"]
    assert slow["status"] == "timed_out" and slow["returncode"] != 0
    assert all(row["reaped"] for row in (normal, failed, slow))
assert not temporary_root.exists()
print("PASS：正常、报错、超时分别记录；子进程已退出，父进程临时目录已清理。")

```

## 相关阅读

进入Part04·13时，再把本组的启动、异常和退出关系对应到rank、进程组与集合操作。DataLoader的worker及张量共享使用PyTorch自己的接口规则。

- [Python官方说明](https://docs.python.org/3.11/library/subprocess.html#subprocess.Popen.communicate)：对照本页接口的等待、异常和退出规则。
- [Part04·13 本地进程集合通信](../04_CUDA_and_System_Optimization/13_Distributed_Communication_Primitives.md)：进入rank、进程组与Gloo结果核对。