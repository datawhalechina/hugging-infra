# 22. Python Threads and Process State | 线程、进程与状态共享

**难度：** Easy | **环境：** CPU（Python标准库） | **标签：** `线程`、`共享状态`、`锁` | **目标人群：** 掌握函数与容器

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/00_Prerequisites/22_Python_Threads_and_Process_State.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## 本节导读

两个任务都把计数器加一，结果为什么可能只增加一次？同一进程内的线程可以访问相同对象，而本例的独立解释器通过JSON接收一份新对象。本节对照这两种状态归属，再检查两次加一怎样相互覆盖、怎样用锁保护。


并发关注多个任务的推进，例如一方等待时另一方继续；并行关注同一时刻确有多个执行单元在工作。本页先检查状态和执行顺序，计算吞吐另用目标负载测量。

**关键词：** 线程、进程、共享状态、互斥锁、丢失更新

![共享字典与独立副本的对照，以及两次加一的交错过程](../public/00_Prerequisites/22_concurrency_mechanism.svg)

## 运行环境

Python 3.10及以上，仅使用标准库。按单元顺序运行；线程访问共享字典，独立子进程由当前Python解释器启动。

## 前置阅读

- [21 子进程启动与生命周期](./21_Python_Process_Lifecycle.md)：理解独立进程怎样接收输入、退出并返回结果。


```python
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Lock

```

## Q1：两个线程看到的是同一个对象吗？

线程是在同一进程内推进任务的执行单元。下面把同一个计数字典交给两个线程，各加一；它们看到相同的对象身份，最终计数为2。Lock是互斥锁：一个线程进入受保护的代码段时，另一个需要等待它退出。

ThreadPoolExecutor管理本例的工作线程，submit安排一次函数调用，返回Future对象。Future保存这次调用的状态和最终结果；result等待并读取它，工作函数失败时也会在这里抛出异常。23节再展开多个Future的收集。
### Q1 验证：同对象身份与锁内更新

```python
def increment(shared, lock):
    """在锁内更新共享状态，返回本线程看到的对象身份。"""
    with lock:
        shared["count"] += 1
    return id(shared)


shared = {"count": 0}
lock = Lock()
with ThreadPoolExecutor(max_workers=2) as pool:
    futures = [pool.submit(increment, shared, lock) for _ in range(2)]
    identities = [future.result(timeout=5) for future in futures]
assert identities == [id(shared), id(shared)]
assert shared["count"] == 2
print("PASS：两个线程访问同一字典，锁保护的更新被保留。")

```

## Q2：传给独立解释器后，父进程的字典会改变吗？

将字典编码为JSON再交给新解释器，子进程解码出自己的对象。它修改的是新对象，父进程要主动读取返回值才能使用变化。这是本例的显式复制方式；共享内存是另一种设计，需要额外说明谁读、谁写和怎样同步。
### Q2 验证：子进程副本与返回结果

```python
state = {"count": 0}
child = """
import json, sys
state = json.load(sys.stdin)
state["count"] += 1
print(json.dumps(state))
"""
result = subprocess.run(
    [sys.executable, "-c", child], input=json.dumps(state),
    capture_output=True, text=True, timeout=10, check=True,
)
returned = json.loads(result.stdout)
assert state == {"count": 0}
assert returned == {"count": 1}
print("PASS：子进程修改副本，父进程显式接收新结果。")

```

## Q3：为什么“先读、再加一、再写回”需要共同保护？

先让线程A和B分别读到旧值0，再让它们都写回0+1，结果就是1，而不是两次加一应得的2。这称为丢失更新。Barrier是本例的会合点：两方读完后才一起放行，稳定构造这个交错；等待超时则抛出异常。

随后沿用Q1的锁，让一方完成“读旧值→加一→写回”后，另一方才开始这三步，最终得到2。只保护最后一次赋值仍会允许两方读到同一旧值，锁需要覆盖完整的读改写过程。
### Q3 验证：固定交错与完整读改写保护

```python
def overwrite_after_read(shared, barrier):
    """刻意固定交错顺序，演示两次更新覆盖为一次。"""
    previous = shared["count"]
    barrier.wait(timeout=5)
    shared["count"] = previous + 1


shared = {"count": 0}
barrier = Barrier(2)
with ThreadPoolExecutor(max_workers=2) as pool:
    jobs = [pool.submit(overwrite_after_read, shared, barrier) for _ in range(2)]
    for job in jobs:
        job.result(timeout=10)
assert shared["count"] == 1

protected = {"count": 0}
with ThreadPoolExecutor(max_workers=2) as pool:
    jobs = [pool.submit(increment, protected, lock) for _ in range(2)]
    for job in jobs:
        job.result(timeout=5)
assert protected["count"] == 2
print("PASS：固定交错复现覆盖；保护完整读改写后得到2。")

```

## 相关阅读

需要把多个任务交给执行器时，继续阅读23，保留任务编号并逐项收集结果。

- [Python官方说明](https://docs.python.org/3.11/library/threading.html)：对照本页接口的等待、异常和退出规则。
- [23 任务分发与结果收集](./23_Python_Task_Submission_and_Results.md)：检查任务乱序完成后的结果对应。