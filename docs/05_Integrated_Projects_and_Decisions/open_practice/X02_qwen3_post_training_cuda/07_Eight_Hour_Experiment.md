# 07 · 组织实验与验收结果

这一章把前七章串成可检查的流程。先核对输入与数据隔离，再用配对题目比较结果。下方代码默认只执行 CPU 检查，正式训练需另行启动。

[课程目录](README.md)　·　[数据说明](data/README.md)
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

## 4　阅读历史实验

以下数据来自同一底座、同一套最终题和一次训练种子。SFT、DPO 和在线分支来自分期完成的实验。这里没有重新调用模型。

| 方法 | Roman 末答 | Gravity 末答 | Equation 末答 | Equation 完整推导 |
|---|---:|---:|---:|---:|
| 基座 | 4/48 | 0/80 | 0/53 | — |
| SFT | 47/48 | 39/80 | 32/53 | 24/53 |
| PPO | — | — | 34/53 | 25/53 |
| GRPO | — | — | 34/53 | 25/53 |

PPO 和 GRPO 各新增同样的两道正确题，没有丢掉原来的 32 道。其中一道的规则仍与题面冲突。两个方法的增益不能相加。横线表示本表未报告该指标。

### Gravity 的压缩结果

| 方案 | 正确题 | 交付均长 | 每题全部生成量 |
|---|---:|---:|---:|
| 单次 SFT | 39/80 | 377.86 | 377.86 |
| SFT 加筛选与备用回答 | 61/80 | 378.09 | 2,646.73 |
| DPO 加筛选与备用回答 | 63/80 | 297.71 | 1,951.94 |

两组都生成 6 个候选，未通过检查时使用另外生成的 SFT 备用回答。与单次 SFT 相比，DPO 组合方案保住了 39 道。同样使用筛选时，DPO 与 SFT 相比多答对 8 道，也丢了 6 道。三种方案在严格过程核验中都是 0/80。

```python
# 交付给用户的长度只算入选回答；总生成量还包括被筛掉的候选和备用回答。
published = {"sft": 377.8625, "dpo_selected": 297.7125, "dpo_generated": 1951.9375}
print(f"交付长度缩短 {1 - published['dpo_selected']/published['sft']:.2%}")
print(f"全部生成量为单次 SFT 的 {published['dpo_generated']/published['sft']:.2f} 倍")
```

## 回顾

把每个结论限定到真正测过的对象。上表的历史实验中，SFT 提高了三类任务的末答正确数。DPO 使模型偏好简解，筛选帮助保留正确题。PPO 和 GRPO 在 Equation 上各有小幅正向变化。更多证据与限制见[实验解读](docs/RESULTS.md)。

[上一章 · 用 GRPO 比较同题回答](06_GRPO.md)　·　[回到目录](README.md)
