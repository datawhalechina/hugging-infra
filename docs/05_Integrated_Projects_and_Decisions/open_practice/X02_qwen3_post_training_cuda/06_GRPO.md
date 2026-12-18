# 06 · 用 GRPO 比较同题回答

同一道 Equation 题采样 8 次。如果其中几份能找到可行规则，几份不能，就可以在同组内比较。组相对策略优化（GRPO）利用这一差异构造优势，不需要单独训练价值头。

[课程目录](README.md)　·　[数据说明](data/README.md)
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
])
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
old = torch.full((2, 3), -2.0)
new = old.clone().requires_grad_()
mask = torch.tensor([[0., 1., 1.], [0., 1., 0.]])
a = adv[0, :2]
loss = group_loss(old, new, a, mask)
torch.testing.assert_close(loss, grpo_clip_loss(old, new, a, mask)["loss"])
# 梯度下降会提高正优势动作的对数概率、降低负优势动作的对数概率。掩码外不变。
loss.backward()
assert torch.all(new.grad[mask == 0] == 0)
assert new.grad[0, 1] < 0 < new.grad[1, 1]
print(new.grad)
```

## 3　读真实实验的组内信号

上面的算例按所有有效位置平均。真实实现逐个处理回答，先在每条回答内按权重归一，再对一个更新窗口里的回答取均值。这样长回答不会因为 token 多而自动占据更大的梯度份额。

历史实验的 192 组里，95 组有奖励差异。另有 45 组在 8 次采样中一次可行规则都没出现。这 45 组属于没有奖励差异的组，不能把两个计数当成所有情况。

```python
# 以下是历史实验统计，非本单元的三组模拟奖励。无可行规则的组已包含在等分组内。
groups = 192
mixed = 95
no_feasible = 45
print(f"有相对学习信号的组占 {mixed/groups:.1%}")
print("其他等分组", groups - mixed - no_feasible)
```

## 回顾

PPO 用价值估计作比较，GRPO 在同一道题的多份回答之间作比较。两者都可能给出对的末答和错的推导。验收时要分别看末答、规则与完整过程。

[上一章 · 用 PPO 学习估计回报](05_PPO.md)　·　[下一章 · 组织实验与验收结果](07_Eight_Hour_Experiment.md)
