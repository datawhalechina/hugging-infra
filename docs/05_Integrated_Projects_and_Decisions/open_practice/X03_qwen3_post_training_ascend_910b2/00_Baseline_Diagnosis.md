# 00 · 在 910B2 上建立基线

先验证单卡 BF16 反向传播，再检查题目是否泄漏。最后用本地 Qwen3 生成一段回答，观察终止条件如何影响评分。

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

## 1　从原始数据到三类任务

课程使用 NVIDIA Nemotron Model Reasoning Challenge 的公开训练数据。先从 9,500 行中选出 3,905 道题，再按题型划分训练、验证和保留测试集。题号、公式和答案都按字符串读取，以免丢掉前导零。

| 题型 | 给定信息 | 需要预测的内容 |
|---|---|---|
| Roman | 数值与罗马数字的对应示例 | 规范的大写罗马数字 |
| Gravity | 时间和下落距离 | 新时刻的下落距离 |
| Equation | 带自定义符号的等式 | 满足规则的输出字符串 |

```python
from collections import Counter
from utils.course_protocol import csv_rows, read_rows, TASKSET
from utils.scoring import verify_visible_output, verify_answer

# 按字符串读取 ID 和答案。把 007 转为整数会让后续的字符串核验失去意义。
parts = {k: csv_rows(k) for k in ("train", "validation", "holdout_test")}
for name, rows in parts.items():
    print(name, len(rows), dict(Counter(r["task_type"] for r in rows)))

example = next(r for r in parts["train"] if r["task_type"] == "gravity")
print(example["prompt"])
```

### 练习 1　检查不同集合之间是否有重复题号

先预测输出：训练、验证、保留测试应分别是 3,123、391、391 题。总数正确够不够？试把一个题号复制到另一个集合，观察总数不变时为什么仍要拒绝这份划分。

```python
def check_splits(parts):
    ids = [row["id"] for rows in parts.values() for row in rows]
    # 拼接后只去重一次，才能同时发现集合内部重复和跨集合重复。题面重复还需单独检查。
    return len(ids) == len(set(ids))
```


```python
assert check_splits(parts)
# 反例中的两条记录分属不同集合，不能只在各集合内部查重。
assert not check_splits({"a": [{"id": "01"}], "b": [{"id": "01"}]})
assert sum(map(len, parts.values())) == 3905
```

## 2　只给正常结束的末答评分

Qwen3 使用非思考模板。聊天模板会在提示末尾放入已闭合的空思考块，模型在正文中展示步骤。评分器从正常结束的正文末行提取答案。达到长度上限时，即使中途出现正确数字也计错。

数值判断采用相对容差 $10^{-2}$ 和绝对容差 $10^{-5}$。Equation 还要另记字符串是否完全一致。比如 `007` 和 `7` 表示同一数值，只有前者保留了两位前导零。
### 练习 2　实现带结束状态的评分入口

同一份正文分别以 `stop` 和 `length` 提交：前者表示正常结束，后者表示预算耗尽。先不改答案，只改结束状态，再在正文前插入未闭合的思考标签。三个结果应为真、假、假。

```python
def score(row, text, finish_reason):
    # 把原题和结束原因交给统一评分器；不要在整段推导里搜索参考答案。
    result = verify_visible_output(row["task_type"], row["prompt"], text,
                                   row["answer"], finish_reason)
    return result["correct"]
```


```python
reply = "Final answer: " + r"\boxed{" + example["answer"] + "}"
assert score(example, reply, "stop")
assert not score(example, reply, "length")
assert not score(example, "<think>unfinished\n" + reply, "stop")
# 数值容差和规范写法是两件事。前导零不改变数值，IIII 却不是 IV 的规范写法。
assert verify_answer("equation_numeric", "007", "7")[0]
assert not verify_answer("numeral_system", "IIII", "IV")[0]
```

## 3　把开发题和最终题分开

提示词对照用 24 道验证题。选择检查点还会用到从训练集预留的 48 道题。这些题不会进入梯度更新。最终对照固定使用另外 181 道验证题。保留测试集只做数据隔离检查。

```python
panels = {k: read_rows(TASKSET / "panels" / f"{k}.jsonl")
          for k in ("preview", "development", "tune", "final")}
# preview 参与调试，可以包含在 tune 中；final 不能参与选点。
ids = {k: {r["id"] for r in group} for k, group in panels.items()}
assert ids["preview"].isdisjoint(ids["development"])
assert ids["preview"] | ids["development"] == ids["tune"]
assert len(ids["tune"]) == 72 and len(ids["final"]) == 181
assert ids["tune"].isdisjoint(ids["final"])
print({key: len(group) for key, group in panels.items()})
```

## 单卡实操 · 在 910B2 上建立基线

本章只生成 16 个新 token，用于检查模板、分词和设备。短前缀没有自然结束时，不能据此填写正式正确率。

**怎样读输出：** 先看 prompt_tokens 是否大于零，再读 prefix。若只生成了一段推导，说明生成链路已跑通，不能据此判断整题对错。

```python
from utils.ascend_labs import preview
# 只取短前缀检查生成链路，不用这个长度上限计算正确率。
probe = preview(model_path, {"P0": example["prompt"]})
assert probe["P0"]["prompt_tokens"] > 0
print(probe)
```

## 回顾

基线要记录数据划分、推理预算和终止条件。完整生成留给统一评测。

[下一章 · 从题面生成可核验的训练数据](01_Synthetic_Data_Engineering.md)
