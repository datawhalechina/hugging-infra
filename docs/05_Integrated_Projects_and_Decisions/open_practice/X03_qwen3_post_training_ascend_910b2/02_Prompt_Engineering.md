# 02 · 用同一张 NPU 对照提示词

每次改变提示都会改变输入长度。先核对示例来源，再用同一张卡、同一模型和相同生成预算观察输出。

先按[运行说明](docs/RUN.md)启动单卡 JupyterLab。每章可独立运行，课堂更新只保存在内存中。

[课程目录](README.md)　·　[数据说明](data/README.md)

```python
import torch
from utils.ascend import check_npu, device as select_device
from utils.course import DEFAULT_MODEL

# 先确认只看见一张 910B2，且 BF16 前向和反向都通过。逻辑设备 0 不等于物理卡号。
print(check_npu())
device = select_device()
model_path = DEFAULT_MODEL
assert device.type == "npu" and device.index == 0
```

## 1　固定问题，只改变提示

| 版本 | 本次新增信息 |
|---|---|
| P0 | 仅保留原题 |
| P1 | 最终答案的书写格式 |
| P2 | 适合当前题型的解题步骤 |
| P3 | 全部同类题可以共用的先验知识 |
| P4 | 从训练集选出的两个示例 |
| P5 | 交卷前的自检要求 |

每次只增加一段，方便在相邻版本间比较。正式实验把 P0 的生成记录作为基线，随后按题号与 P1 至 P5 比较。课堂先核对输入，不把前缀或历史分数当成本次评测。

```python
from utils.prompts import build_prompt_variants
from utils.course_protocol import csv_rows, TASKSET, read_rows
import pandas as pd

panel = read_rows(TASKSET / "panels/preview.jsonl")
sample = next(r for r in panel if r["task_type"] == "gravity")
# 使用字段白名单。构造提示只需要题号、题型和题面，不能把整行的参考答案传进去。
public_row = {k: sample[k] for k in ("id", "task_type", "prompt")}
variants, info = build_prompt_variants(public_row)
print(variants["P0"])
```

### 练习 1　找出相邻提示之间新增的文本

把 P1 想成“原题 + 格式要求”。只有旧文本完整地出现在开头，按旧长度切片才表示新增内容。如果旧句子被悄悄替换，字符数仍可能变长，却不能把成绩变化归因于新增段落。

```python
def additions(variants):
    result = {}
    for i in range(1, 6):
        old, new = variants[f"P{i-1}"], variants[f"P{i}"]
        # 先验证前缀，再按字符位置切片。strip 只用于展示差异，不改传给模型的文本。
        if not new.startswith(old):
            raise ValueError("已有的提示被改写了")
        result[f"P{i}"] = new[len(old):].strip()
    return result
```


```python
# 先核对 P0 没改写原题，再看“解题步骤”和“自检要求”分别引入了什么。
delta = additions(variants)
assert all(delta.values()) and variants["P0"] == sample["prompt"]
print(delta["P2"])
print(delta["P5"])
```

## 2　核查示例来源

用于示范的答案可以出现在提示中，但当前题目的参考答案、隐藏规则和生成参数不得传给构造函数。训练集和验证集可能共享数字或符号，所以只搜索答案字符串并不能证明是否泄漏。
### 练习 2　对照训练题号和验证题号

必须恰好选两条、题号互异、全部来自训练集，且都不在本次评价题里。请构造三条记录但只有两个不同题号的反例：如果只检查去重后的长度，就会错误放行。

```python
def valid_examples(meta, train_ids, evaluation_ids):
    selected = meta["few_shot_ids"]
    # 原列表长度控制示例数，集合大小控制唯一性；二者不能相互替代。
    ids = set(selected)
    return len(selected) == len(ids) == 2 and ids <= train_ids and ids.isdisjoint(evaluation_ids)
```


```python
train_ids = {r["id"] for r in csv_rows("train")}
preview_ids = {r["id"] for r in panel}
assert valid_examples(info, train_ids, preview_ids)
assert not valid_examples({"few_shot_ids": [sample["id"], sample["id"]]}, train_ids, preview_ids)
first, second = info["few_shot_ids"]
assert not valid_examples({"few_shot_ids": [first, second, first]}, train_ids, preview_ids)
assert not valid_examples(info, train_ids, {first})
# 对 24 道题逐一复建提示并比对冻结文本，避免只验证展示的这一道。
sizes = []
for row in panel:
    query = {k: row[k] for k in ("id", "task_type", "prompt")}
    versions, meta = build_prompt_variants(query)
    assert valid_examples(meta, train_ids, preview_ids)
    assert versions == {"P0": row["prompt"], **row["diagnostic_prompts"]}
    sizes.append({"task": row["task_type"], **{k: len(v) for k, v in versions.items()}})
print(pd.DataFrame(sizes).groupby("task").mean().round(1))
```

上表按字符数比较提示。下面继续测量实际送入 910B2 的 token 数和生成前缀。
## 单卡实操 · 用同一张 NPU 对照提示词

从六版提示中选择 P0 和 P5。两次都采用贪心解码，比较实际提示 token 数及回答前缀。完整对照使用第 07 章的 24 道统一题单。

**怎样读输出：** 先比较两行的输入 token 数，再读回答前缀。P5 比 P0 长只能说明输入开销增大；前缀不同不能证明正确率提高。

```python
from utils.ascend_labs import preview
# 只改变输入提示，模型和解码设置相同。token 数要在应用聊天模板后比较。
result = preview(model_path, {k: variants[k] for k in ("P0", "P5")})
for name, item in result.items():
    print(name, item["prompt_tokens"], item["prefix"])
assert result["P5"]["prompt_tokens"] > result["P0"]["prompt_tokens"]
```

## 回顾

比较提示时同时记录输入开销与答对的题号。

[上一章 · 从题面生成可核验的训练数据](01_Synthetic_Data_Engineering.md)　·　[下一章 · 用监督微调学习解题过程](03_SFT.md)
