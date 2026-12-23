# 21. Python Process Lifecycle | 子进程启动与生命周期

**难度：** Easy | **环境：** CPU（Python标准库） | **标签：** `Python`、`子进程`、`退出状态` | **目标人群：** 掌握函数与容器

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/00_Prerequisites/21_Python_Process_Lifecycle.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## 本节导读

运行数据处理脚本时，主程序已经开始等待，另一个Python进程却可能正在报错。怎样确认它是否启动、处理了什么，以及是否正常退出？

本节沿“传入数据 → 等待退出 → 读取结果”跟踪父子进程，比较正常完成、报错和非主入口执行。学完后可以结合输出与返回码判断任务状态，并说明主入口保护怎样避免载入文件时重复执行任务。

**关键词：** 进程、标准输入、标准输出、返回码、主入口

![父进程输入、子进程执行与退出结果的两条泳道](../public/00_Prerequisites/21_concurrency_mechanism.svg)

## 运行环境

Python 3.10及以上，仅使用标准库。按单元顺序运行，子进程由当前Python解释器启动；页内示例可在脚本或Jupyter中运行。

## 前置阅读

- [01 Python数据与函数](./01_Python_Essentials_for_LLM.md)：理解列表、字典、函数调用与异常。
- [04 配置与运行文件](./04_Python_Config_and_Data_Entry.md)：理解路径、文件读写与临时资源。


```python
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

```

## Q1：一个独立Python进程怎样接收输入并返回结果？

进程是操作系统管理的执行单元，有自己的进程编号（PID）和解释器状态。发起任务的称为父进程，新启动的称为子进程。下面把列表[2, -3, 0]编码成JSON文本交给子进程，它计算平方后返回[4, 9, 0]，父进程的原列表保持不变。

标准输入（stdin）是本例送入JSON的通道，标准输出（stdout）用于返回结果；`sys.executable`指向当前Python解释器，-c让新解释器执行后面的代码字符串。`subprocess.run`等待子进程退出，再返回输出与退出状态。
### Q1 验证：父子PID、正常输入与空输入

```python
WORKER = """
import json
import os
import sys

values = json.load(sys.stdin)
print(json.dumps({"pid": os.getpid(), "squares": [x * x for x in values]}))
"""


def run_worker(values):
    """向独立解释器发送JSON，等待其退出并读取结果。"""
    completed = subprocess.run(
        [sys.executable, "-c", WORKER], input=json.dumps(values),
        capture_output=True, text=True, timeout=10, check=True,
    )
    return json.loads(completed.stdout)


values = [2, -3, 0]
report = run_worker(values)
assert report["pid"] != os.getpid()
assert report["squares"] == [4, 9, 0] and values == [2, -3, 0]
assert run_worker([])["squares"] == []
print("PASS：父子进程不同，输入通过JSON传递，结果保持对应。")

```

## Q2：有输出是否就说明任务成功？

标准错误（stderr）是另一条输出通道，本例用它发送诊断信息。返回码0按约定表示成功，非零表示失败；stderr有内容本身并不等于失败。下面的子进程先打印started，再把invalid input写到stderr，最后以返回码3退出，因此父进程要结合返回码和实际结果判断。

Q1的`check=True`会自动把非零退出转成`CalledProcessError`；本例先保留`CompletedProcess`结果，再调用`check_returncode`得到同类异常，便于同时查看正常输出和错误信息。
### Q2 验证：已有输出与失败退出码

```python
failed = subprocess.run(
    [sys.executable, "-c",
     "import sys; print('started'); print('invalid input', file=sys.stderr); sys.exit(3)"],
    capture_output=True, text=True, timeout=10,
)
assert failed.returncode == 3
assert failed.stdout.strip() == "started"
assert "invalid input" in failed.stderr
try:
    failed.check_returncode()
except subprocess.CalledProcessError as error:
    assert error.returncode == 3 and "invalid input" in error.stderr
else:
    raise AssertionError("失败返回码应转为异常")
print("PASS：已有进度输出仍可能失败，原始错误保留。")

```

## Q3：为什么启动脚本要保护主入口？

直接运行脚本时，Python把它的__name__设为'__main__'；作为模块使用时则采用模块名。把执行任务的入口放进`if __name__ == '__main__'`，可以让同一文件既被直接运行，也被其他程序载入而不重复执行主任务。

下面将临时脚本运行两次：第一次直接运行，第二次用runpy.run_path并指定另一个模块名，模拟非主入口执行。第二次仍会定义main函数，但不会调用它。这个例子检查入口条件；后续multiprocessing的spawn还需要让工作函数能从模块导入。
### Q3 验证：直接运行、非主入口执行与临时目录

```python
SCRIPT = """
def main():
    "仅在直接运行时执行示例任务。"
    print("task executed")

if __name__ == "__main__":
    main()
"""

with tempfile.TemporaryDirectory(prefix="part00_entry_") as directory:
    worker_path = Path(directory) / "worker.py"
    worker_path.write_text(SCRIPT, encoding="utf-8")
    direct = subprocess.run(
        [sys.executable, str(worker_path)], capture_output=True,
        text=True, timeout=10, check=True,
    )
    imported = subprocess.run(
        [sys.executable, "-c",
         "import runpy, sys; runpy.run_path(sys.argv[1], run_name='imported_worker')",
         str(worker_path)],
        capture_output=True, text=True, timeout=10, check=True,
    )
    assert direct.stdout.strip() == "task executed"
    assert imported.stdout == ""
assert not worker_path.exists()
print("PASS：直接运行执行主任务，模拟非主入口执行时不调用main，临时文件已释放。")

```

## 相关阅读

进程已有清楚的输入和退出结果，下一节比较线程共享状态与进程独立状态。

- [Python官方说明](https://docs.python.org/3.11/library/subprocess.html)：对照本页接口的等待、异常和退出规则。
- [22 线程、进程与状态共享](./22_Python_Threads_and_Process_State.md)：比较线程共享字典与进程显式传值。