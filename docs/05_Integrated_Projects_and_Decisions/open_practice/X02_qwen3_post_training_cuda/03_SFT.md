# 03 · 用监督微调学习解题过程

监督微调（SFT）让模型根据题面预测教师答案。我们先检查教师实际写了什么，再用一个可以手算的例子确定哪些位置应该贡献损失。

[课程目录](README.md)　·　[数据说明](data/README.md)
## 1　把教师答案放进训练序列

三类题共 22,272 份教师答案。Roman 展开位值，Gravity 给出每次观测的贡献与累计值，Equation 先比较候选规则再验算。先读一份 Equation 教师。

```python
from collections import Counter
import torch
import torch.nn.functional as F
from utils.course_protocol import TASKSET, ROOT, read_rows, read
from utils.course_06b_sft import schedule, learning_rate
from utils.sft import collate_causal_examples

# 教师记录已按训练段排列。先统计题型，再查看一条样本中输入与监督目标的边界。
teachers = read_rows(TASKSET / "sft.jsonl")
cfg = read(ROOT / "configs/course.json")["sft"]
print(Counter(r["task_type"] for r in teachers))
row = next(r for r in teachers if r["task_type"] == "equation_numeric")
print(row["prompt"], row["completion"], sep="\n")
```

## 2　屏蔽提示位置

聊天模板设置 `enable_thinking=False`。空思考块和助手起始标记属于提示。回答包含可见推导、末答和一个结束符 EOS。把提示与补齐位置的标签设为 `-100`，让交叉熵忽略这些位置。

下面用小整数代替 token 编号。真实编码由 `utils.sft.encode_chat_example` 检查前缀边界，超长样本会报错。
### 练习 1　保留回答与 EOS 的监督信号

例如提示 [1, 2]、回答 [3, 4]、结束符 5。输入是 [1, 2, 3, 4, 5]，标签应是 [-100, -100, 3, 4, 5]。提示仍作为上下文可见，只是不要求模型预测提示本身。比较第二行的末位：补齐位置既不参与注意力，也不贡献损失。

```python
def encode_ids(prompt, answer, eos):
    # EOS 也需要预测，否则模型学不到何时停止；提示位置只屏蔽标签，不删除输入。
    target = answer + [eos]
    return {"input_ids": prompt + target,
            "labels": [-100] * len(prompt) + target,
            "prompt_length": len(prompt)}
```


```python
# 两条回答故意相差一个 token，便于同时检查左侧的提示掩码和右侧的补齐掩码。
items = [encode_ids([1, 2], [3, 4], 5), encode_ids([1, 2], [4], 5)]
batch = collate_causal_examples(items, pad_token_id=0)
assert batch["labels"].tolist() == [[-100, -100, 3, 4, 5], [-100, -100, 4, 5, -100]]
print(batch)
```

## 3　为什么要把标签左移一位

位置 $t$ 的输出预测位置 $t+1$ 的 token。先计算每个有效位置的负对数概率，再在每条回答内取均值。最后让批次里的每个样本拥有相同的权重。

$$L=\frac{1}{B}\sum_{b=1}^{B}\frac{1}{|A_b|}\sum_{t\in A_b}-\log p_\theta(y_{b,t}\mid x_b,y_{b,<t}).$$

这里 $A_b$ 只包含回答和 EOS。若直接对所有有效 token 求均值，长回答对总损失的影响会更大。
### 练习 2　计算每条回答等权的交叉熵

设 logits 的形状为 [批量, 序列长度, 词表大小]。裁去最后一列时间步，配对从第二个位置开始的标签，再把词表维移到交叉熵要求的第 2 维。全零 logits 对 6 个词给出相同概率，所以初始损失应为 ln(6) ≈ 1.792。

```python
def response_loss(logits, labels):
    # 位置 1 的 logits 预测位置 2 的首个回答 token，而不是位置 1 的提示 token。
    target = labels[:, 1:]
    losses = F.cross_entropy(logits[:, :-1].transpose(1, 2), target,
                             reduction="none", ignore_index=-100)
    # 先按各自有效长度归一化，再平均两条回答。空回答会让分母为零，应主动报错。
    counts = (target != -100).sum(1)
    if (counts == 0).any():
        raise ValueError("存在空回答")
    return (losses.sum(1) / counts).mean()
```


```python
logits = torch.zeros(2, 5, 6, requires_grad=True)
loss = response_loss(logits, batch["labels"])
torch.testing.assert_close(loss, torch.tensor(6.).log())
loss.backward()
# 第 0 步预测被忽略的提示；第二行第 3 步预测补齐；第一行第 1 步应提高编号 3 的分数。
assert logits.grad[:, 0].abs().sum() == 0
assert logits.grad[1, 3].abs().sum() == 0
assert logits.grad[0, 1, 3] < 0
print("初始损失", loss.item())

# 全零 logits 无法分辨两种平均方式。只降低第一条的一个正确分数，检查它的权重是 1/6 而非 1/5。
uneven = logits.detach().clone()
uneven[0, 1, 3] = -1
per_token = F.cross_entropy(uneven[:, :-1].transpose(1, 2), batch["labels"][:, 1:], reduction="none")
expected = (per_token[0, 1:4].mean() + per_token[1, 1:3].mean()) / 2
torch.testing.assert_close(response_loss(uneven, batch["labels"]), expected)
```

## 4　规划训练批次

训练使用秩为 16 的 LoRA 适配器，冻结基座并训练低秩增量。每一段从短到长分桶，再打乱不同题型的批次。同一批内只包含一种题型。12 段共 1,776 步，每段用新题。

Gravity 在 24 道开发题上至少答对 5 道才可入选。合格检查点先比较 Gravity 和 Equation 答对题数之和，同分优先看 Equation。最终题不参与选点。

```python
# 每段有 1,856 条记录。每种题型的批大小不同，因此按题型计算步数后再求和。
width = len(teachers) // cfg["max_rounds"]
plan = schedule(teachers[:width], cfg, seed=17012)
assert len(plan) == 148 and sum(len(ids) for _, ids in plan) == width
print("每段更新次数", Counter(task for task, _ in plan))
print("第 1、60、1776 步的学习率", [learning_rate(cfg, t) for t in (1, 60, 1776)])
```

## 回顾

历史实验选中第 9 段的第 1,332 步。后续三种方法从同一份 SFT 权重分别出发。比较前先检查模板、标签和题单，避免把这些差异归给训练算法。

[上一章 · 逐步改写提示词](02_Prompt_Engineering.md)　·　[下一章 · 用偏好数据学习简解](04_DPO.md)
