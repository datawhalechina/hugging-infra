# 23. Python Task Submission and Results | 任务分发与结果收集

**难度：** Easy | **环境：** CPU（Python标准库） | **标签：** `Future`、`任务编号`、`结果收集` | **目标人群：** 掌握函数与容器

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/00_Prerequisites/23_Python_Task_Submission_and_Results.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## 本节导读

给三个文本片段安排检查后，最先提交的任务不一定最先完成。若只把结果依次追加，后续就可能把某条结果配给错误输入。Future表示一次已安排调用的状态和结果，任务编号用来辨认每份输入与返回值。

本节分别观察提交顺序、完成顺序和整理后的输入顺序，并保留每项任务的成功或失败。学完后可以按编号还原结果，区分空文本的正常返回与任务报错，并发现重复使用的任务编号。

**关键词：** Future、任务编号、提交顺序、完成顺序、结果收集

![提交、完成和按编号恢复的三种顺序](../public/00_Prerequisites/23_concurrency_mechanism.svg)

## 运行环境

Python 3.10及以上，仅使用标准库中的线程执行器与Future。按单元顺序运行，后面的例子沿用前面定义的结果收集函数。

## 前置阅读

- [22 线程、进程与状态共享](./22_Python_Threads_and_Process_State.md)：理解线程执行器中的共享对象，以及Future怎样连接一次调用与结果。


```python
from concurrent.futures import Future, ThreadPoolExecutor, as_completed

```

## Q1：提交任务后拿到的Future是什么？

Future代表一次已提交调用的状态与最终结果。submit返回时任务可能尚未完成；result读取结果，工作函数报错时也在这里重新抛出。先建立Future到任务编号的映射，再用as_completed遍历已完成的调用。
### Q1 验证：Future与任务编号映射

```python
def count_words(text):
    """用空白分词，返回本例文本的词数。"""
    return len(text.split())


def collect_results(future_ids):
    """按任务身份保存结果，逐项保留执行异常。"""
    results = {}
    for future in as_completed(future_ids, timeout=10):
        task_id = future_ids[future]
        if task_id in results:
            raise ValueError("任务编号重复")
        try:
            results[task_id] = {"status": "ok", "value": future.result()}
        except Exception as error:
            results[task_id] = {"status": "failed", "error": type(error).__name__}
    return results


tasks = {"a": "one two", "b": "", "c": "three"}
with ThreadPoolExecutor(max_workers=2) as pool:
    future_ids = {pool.submit(count_words, text): key for key, text in tasks.items()}
    results = collect_results(future_ids)
assert {key: row["value"] for key, row in results.items()} == {"a": 2, "b": 0, "c": 1}
print("PASS：所有结果按任务编号对应原输入。")

```

## Q2：一项失败后，其他任务的结果怎样保留？

三个输入中，valid包含两词，empty为空文本，invalid为None。前两项分别返回2和0，第三项调用split时抛出AttributeError。collect_results逐项保存结果或异常类型，因此一次失败后仍能看到其他任务的结果。

本例等待三个任务都结束，再汇总2项成功和1项失败。整体收集超时会直接抛出TimeoutError，尚未结束的任务如何停止留到24节；这里没有返回未完成任务清单。
### Q2 验证：成功、失败和空文本分别保留

```python
tasks = {"valid": "one two", "invalid": None, "empty": ""}
with ThreadPoolExecutor(max_workers=2) as pool:
    results = collect_results({
        pool.submit(count_words, text): task_id for task_id, text in tasks.items()
    })
assert set(results) == set(tasks)
assert results["valid"] == {"status": "ok", "value": 2}
assert results["empty"] == {"status": "ok", "value": 0}
assert results["invalid"] == {"status": "failed", "error": "AttributeError"}
assert sum(row["status"] == "ok" for row in results.values()) == 2
print("PASS：3项中2成功、1失败，输入身份完整保留。")

```

## Q3：结果顺序改变后，还能与输入逐项对应吗？

提交顺序为first、second、third，下面用手动Future模拟一个执行器：先完成third并立即收集，再完成second，最后first。每次只新增一个完成结果，明确检查读到的顺序为third、second、first，再按输入编号还原为10、20、30。

set_result在这里用于构造测试，日常提交任务由执行器设置结果。先将所有Future完成再统一收集，只能检查映射，无法据此断言先前的完成次序。
### Q3 验证：原顺序恢复、空集合与重复编号

```python
ordered_ids = ["first", "second", "third"]
expected = {"first": 10, "second": 20, "third": 30}
pending = {key: Future() for key in ordered_ids}
future_ids = {future: key for key, future in pending.items()}
completed = as_completed(future_ids, timeout=10)
completion_order, by_id = [], {}
for key in reversed(ordered_ids):
    pending[key].set_result(expected[key])
    finished = next(completed)
    finished_id = future_ids[finished]
    completion_order.append(finished_id)
    by_id[finished_id] = finished.result()
assert completion_order == ["third", "second", "first"]
assert [by_id[key] for key in ordered_ids] == [10, 20, 30]

collected = collect_results(future_ids)
assert [collected[key]["value"] for key in ordered_ids] == [10, 20, 30]
assert collect_results({}) == {}

duplicates = {Future(): "same", Future(): "same"}
for future in duplicates:
    future.set_result(0)
try:
    collect_results(duplicates)
except ValueError as error:
    assert "重复" in str(error)
else:
    raise AssertionError("重复任务编号应被发现")
print("PASS：按输入顺序还原，空集合和重复编号均有明确行为。")

```

## 相关阅读

如果任务没有按期结束，收集结果的超时还不等于停止任务。24节继续区分等待超时、取消和退出清理。

- [Python官方说明](https://docs.python.org/3.11/library/concurrent.futures.html)：对照本页接口的等待、异常和退出规则。
- [24 超时、取消与资源清理](./24_Python_Timeout_Cancellation_and_Cleanup.md)：区分等待超时、排队取消与任务退出。