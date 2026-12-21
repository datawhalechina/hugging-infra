# 06 · 在昇腾上用 GRPO 比较同题回答

同题采样八次，检查奖励方差和可用梯度。比较 GRPO 与 PPO 的基线来源，解释为什么一批全对的回答也可能没有更新。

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

## 1　组内的差异从哪里来

第 05 章的公开规则核验器也用于本章。每行代表同一道题的 8 份回答。下面的分值专门用于演示三种情况，分别是组内有差异、全部失败和分值相同但非零。

```python
import torch
from utils.grpo import group_advantage, grpo_clip_loss

# 每行是同一道题的多份回答。后两行均值不同，但组内都没有能区分好坏的信号。
rewards = torch.tensor([
    [1., .4, .6, 0., .4, .4, 0., .8],
    [0.] * 8,
    [.4] * 8,
], device=device)
```

对第 $i$ 个回答，令 $A_i=(r_i-\bar r)/(\sigma+\epsilon)$。这里的 $\sigma$ 是组内总体标准差。标准差不超过 $10^{-6}$ 的整组优势设为零。
### 练习 1　计算每组优势并处理零方差

想象一组只有 [0, 1] 两份回答。组均值与总体标准差都是 0.5，优势约为 [−1, 1]。改成 [1, 1] 时，虽然全对，优势却都为零。试着预测第三行全部是 0.4 时的结果。

```python
def relative_advantage(rewards, eps=1e-6):
    # 沿回答维统计，每道题保留一个均值。保留长度为 1 的维度，才能按行广播。
    center = rewards.mean(dim=1, keepdim=True)
    scale = rewards.std(dim=1, unbiased=False, keepdim=True)
    # 分母加 eps 防止除零，where 另行屏蔽几乎无差异的整组。
    return torch.where(scale > eps, (rewards - center)/(scale + eps), 0.)
```


```python
adv = relative_advantage(rewards)
# 均值接近零不等于没有信号。对比第一行的正负优势与另外两行的全零优势。
expected, means, stds = group_advantage(rewards)
torch.testing.assert_close(adv, expected)
assert adv[1:].abs().sum() == 0
assert abs(adv[0].mean().item()) < 1e-6
print("平均分", means, "标准差", stds)
print("第一组优势", adv[0])
```

## 2　把回答优势分配到动作

每个回答只有一个优势值，所有有效回答位置共用这个值。旧概率来自生成时的策略。策略损失也使用截断，忽略提示和补齐。先用两个回答的三个动作演示形状对齐。
### 练习 2　把回答级优势广播到 token 位置

这里取第一组的前两份回答，沿用整组八份回答算出的优势，不重新做二元标准化。优势从 [2] 变成 [2, 1]，与 [2, 3] 的概率比相乘。有效动作一共三个；预测一下哪几个位置的梯度必须为零。

```python
def group_loss(old, new, adv, mask):
    ratio = (new - old).exp()
    # 在末尾增加一维，让同一条回答的所有有效动作共享优势，而不是逐列配对。
    a = adv[:, None]
    objective = torch.minimum(ratio * a, ratio.clamp(.8, 1.2) * a)
    # 这个小例子按有效 token 总数取均值。分母不能包含补齐位置。
    return -(objective * mask).sum() / mask.sum().clamp_min(1)
```


```python
old = torch.full((2, 3), -2.0, device=device)
new = old.clone().requires_grad_()
mask = torch.tensor([[0., 1., 1.], [0., 1., 0.]], device=device)
a = adv[0, :2]
loss = group_loss(old, new, a, mask)
torch.testing.assert_close(loss, grpo_clip_loss(old, new, a, mask)["loss"])
# 梯度下降会提高正优势动作的对数概率、降低负优势动作的对数概率。掩码外不变。
loss.backward()
assert torch.all(new.grad[mask == 0] == 0)
assert new.grad[0, 1] < 0 < new.grad[1, 1]
print(new.grad)
```

## 3　计算能提供学习信号的组数

统计刚才构造的样例。真实训练中，每轮作业的 `group_reward_audit.json` 也会记录有效组占比。

注意：上面的简化损失按有效动作平均。正式训练先在每份回答内按权重归一化，再在更新窗口内平均，避免较长的回答仅凭长度占据更大权重。

```python
# 和优势函数共用同一阈值，避免把浮点舍入误差计为有效信号。
active = stds > 1e-6
print("有效组", int(active.sum()), "总组数", active.numel())
assert int(active.sum()) == 1
```

## 单卡实操 · 在昇腾上用 GRPO 比较同题回答

沿用第 05 章的两种首 token 和温度，按当前策略抽取 8 次，直接从组内奖励计算优势。所有动作得到同分时跳过优化器，避免权重衰减产生无信号的更新。正式实验每题采样 8 份完整回答。

**怎样读输出：** 若 updated 为假且原因是 zero group variance，先检查八个奖励是否完全相同。即使八次全对也没有相对优势，无需为通过测试反复重抽。

```python
from utils.ascend_labs import online_step
# 随机抽样允许八次恰好同分，此时不做参数更新才符合预期。
result = online_step(model_path, "grpo")
assert result["updated"] == (len(set(result["rewards"])) > 1)
print(result)
```

## 回顾

组内差异决定学习信号。正式报告要同时记录无信号组与末答正确数。

[上一章 · 用 PPO 学习估计回报](05_PPO.md)　·　[下一章 · 组织实验与验收结果](07_Eight_Hour_Experiment.md)
