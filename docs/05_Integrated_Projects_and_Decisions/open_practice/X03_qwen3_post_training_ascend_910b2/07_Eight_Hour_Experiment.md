# 07 · 组织单卡 910B2 实验并验收

在单卡上核对设备、训练预算和数据协议。读懂训练进度、HBM 监控和结果文件，按题比较同一次实验的基座与训练后策略。

先按[运行说明](docs/RUN.md)启动单卡 JupyterLab。每章可独立运行，课堂更新只保存在内存中。

[课程目录](README.md)　·　[数据说明](data/README.md)

```python
from utils.ascend import check_npu

# 这一步只核对当前设备；训练期间的显存数据必须从对应作业的记录中读取。
print(check_npu())
```

## 1　先锁定数据和评价方式

| 阶段 | 输入 | 判断依据 |
|---|---|---|
| 00–02 | 24 道提示对照题 | 相同原题、示例来源及评分规则 |
| 03 | 三类教师和 72 道开发题 | Gravity 至少 5/24，按开发表现选点 |
| 04 | 128 对同题解答 | 保住原先正确题，同时缩短全题及共同正确题的均长 |
| 05–06 | 192 道在线训练题 | 先在独立资格题达到 12/40，再检查奖励是否有学习信号 |
| 最终对照 | 181 道固定验证题 | 按题型和方法比较，记录新增和丢失的正确题 |

训练数据、资格题与开发题在训练前分开。DPO、PPO、GRPO 都从同一份选定的 SFT 权重开始。

```python
from utils.course import check_data, CONFIG
from utils.settings import RUN as run
from utils.course_protocol import read

# 读取当前项目指向的题库并重新校验，不从历史报告复制题数或超参数。
audit = check_data()
config = read(CONFIG)
print(audit)
print(config["model_id"], config["evaluation"])
assert not config["evaluation"]["enable_thinking"]
```

### 练习 1　从配置计算训练预算

这里计算的是按计划跑满的上限，不是实际完成量。SFT 按段计步，DPO 每累计 4 对更新一次，在线分支按“轮数 × 每轮题数 × 每题回答数”计数。资格不足会跳过分支，首轮共用采样也不能重复计算实际生成成本。

```python
def budget(config):
    s = config["sft"]
    d = config["dpo"]
    online = config["online"]
    # 当前 DPO 只跑一个 epoch 且偏好对能整除累积步数。改动配置时不要静默舍弃尾批。
    if d["epochs"] != 1 or d["prompts"] % d["gradient_accumulation"]:
        raise ValueError("请按新配置重新计算 DPO 预算")
    return {
        "sft_steps": s["steps_per_round"] * s["max_rounds"],
        "dpo_steps": d["prompts"] // d["gradient_accumulation"],
        "responses_per_online_method": online["prompts_per_task"] * online["max_rounds"] * online["candidates"],
    }
```


```python
# 前两项是优化器步数，最后一项是每种在线方法使用的回答数，不是反向传播次数。
plan = budget(config)
assert plan == {"sft_steps": 1776, "dpo_steps": 32, "responses_per_online_method": 1536}
print(plan)
```

## 2　运行正式实验

按[运行说明](docs/RUN.md)准备本地配置，在项目目录执行 `python -m utils.course full`。这会按同一标签依次登记、探测、训练和核对，默认每次最多训练 8 小时。课堂练习不启动这个命令，选择检查点时不读取最终题成绩。

先查看 `status`：没有报告时不能把零个作业当成零分。时间窗口用尽且状态为 `paused` 时，沿用相同配置执行 `train`，完成后执行 `close`。若报告为 `gravity_floor_failed`，说明没有合格的 SFT 候选，并非模型答对零题。

```python
from utils.practice import execute_stage
# 只读状态，不创建训练作业；检查这里的标签是不是自己登记的那一次。
print(execute_stage("status"))
```

实际训练请关闭占卡内核。中断后，在原环境继续用相同的标签和输入；已完成的作业会核对哈希后复用。
## 3　按题号比较

假如两次都答对三道题，第二次可能修好一道，也可能同时丢掉一道。只比较平均分看不到这种交换。下面先用四道示例题检验比较方法。
### 练习 2　把正确题划分为保留、新增和丢失

按题号配对，而不是按行号。新增数减去丢失数等于净变化。下面两次都是 3/4，但 b 从对变错，c 从错变对。默认验收只限制每类的净变化，不要求逐题零损失；第 04 章的压缩筛选要求更严格。

```python
def paired(before, after):
    # 缺失记录不等于答错。只有两份报告覆盖完全相同的题号，才可以比较。
    if before.keys() != after.keys():
        raise ValueError("两边的题单不同")
    a = {i for i in before if before[i]}
    b = {i for i in after if after[i]}
    return {"kept": a & b, "gained": b - a, "lost": a - b}
```


```python
old = dict(a=True, b=True, c=False, d=True)
new = dict(a=True, b=False, c=True, d=True)
# 字典顺序不影响比较；即使两边题数相等，只要题号不同也要拒绝。
changes = paired(old, new)
assert changes == {"kept": {"a", "d"}, "gained": {"c"}, "lost": {"b"}}
print(changes)

try:
    paired(old, dict(a=True, b=False, c=True, e=True))
except ValueError:
    print("已拒绝等长但题号不同的题单")
else:
    raise AssertionError("不能比较不同题单")
```

## 4　按本次 910B2 的报告验收

读取本次报告中各题型的正确题号，逐题计算新增和丢失。没有报告时不填入历史成绩。

```python
# 只读取当前 run_label 的报告。没有候选时不能从空字典推断各类正确率。
report_path = run / "report.json"
if report_path.is_file():
    report = read(report_path)
    print(report["status"])
    for task, methods in report.get("correct_ids", {}).items():
        a, b = set(methods["base"]), set(methods["sft"])
        print(task, "基座", len(a), "SFT", len(b), "新增", len(b-a), "丢失", len(a-b))
else:
    print("尚无本次报告。训练结束后重新运行本格。")
```

## 单卡实操 · 验收运行记录

从数据检查格设置的 `run` 目录读取记录。已登记时核验冻结题单，读取最近完成作业的采样 HBM 峰值。如果尚未登记实验，本格只给出提示。

**怎样读输出：** 采样峰值按整卡字节数除以 2 的 30 次方换算为 GiB。只展示一个作业不能代替全程验收，正式判断请运行 close。

```python
from utils.course_protocol import check_protocol
# 先核验冻结协议。作业还在运行时记录可能只有状态，不能把缺失的峰值当成零。
if (run / "protocol.json").is_file():
    protocol = check_protocol(run, CONFIG)
    print("最终题批次数", len(protocol["final_batches"]))
    state = read(run / "state.json") if (run / "state.json").exists() else {}
    done = [(k, v["guard"]) for k, v in state.get("jobs", {}).items() if v["guard"]["status"] == "completed"]
    if done:
        key, guard = max(done, key=lambda item: item[1]["started_at_unix"] + item[1]["wall_seconds"])
        print(key, "采样峰值 GiB", round(guard["device_peak_sampled_bytes"] / 2**30, 2))
else:
    print("尚未登记实验，请按本章第 2 节执行 prepare。")
```

## 回顾

只把当前运行目录中的数据记为本次 910B2 结果。此前的[历史实验](docs/RESULTS.md)可作为比较参考。

[上一章 · 用 GRPO 比较同题回答](06_GRPO.md)　·　[回到目录](README.md)
