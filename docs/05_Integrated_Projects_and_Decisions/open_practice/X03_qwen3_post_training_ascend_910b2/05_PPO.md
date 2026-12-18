# 05 · 在昇腾上用 PPO 更新策略与价值头

先将奖励与动作位置对齐，再用 Qwen3 的隐藏向量训练策略和 FP32 价值头。观察策略损失和价值误差各自提供的信号。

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

## 1　先看一道 Equation 的奖励

在线训练只使用 Equation。每道题从当前策略采样 8 份回答。规则必须与题面所有公开约束相容。不可行的声明得零分，即使末答碰巧正确。对规则可行的回答，按下表累加奖励。

| 核验内容 | 分值 |
|---|---:|
| 声明可行规则 | 0.40 |
| 末答符合声明规则的执行结果 | 0.20 |
| 与参考字符串完全相同 | 0.15 |
| 末答通过官方评分 | 0.05 |
| 示例与查询的两行验算 | 各 0.05 |
| 完整推导通过核验 | 0.10 |

下面只用求解器构造正反例来测试打分。真正更新时必须使用当前策略采样的文本、token 编号和采样时记录的对数概率。

```python
import torch
from utils import solvers
from utils.course_protocol import TASKSET, read_rows
from utils.course_06b_data import equation_teacher
from utils.course_06b_v4 import score_online
from utils.ppo import compute_gae, ppo_clip_loss, value_loss

q = read_rows(TASKSET / "online.jsonl")[0]
answer = equation_teacher(q, vars(solvers), contrast=True)
good = dict(answer, original_prompt=q["prompt"], sample_id=q["id"],
            predicted=q["answer"], expected_answer=q["answer"], correct=True,
            finish_reason="stop", truncated=False)
# 只破坏规则声明，保留正确末答。这能检验评分器是否真的先判断规则可行性。
bad = dict(good, completion=good["completion"].replace("Rule: ", "Rule: invalid_"))
score_online([good, bad], vars(solvers))
assert good["reward_components"]["combined"] == 1
assert bad["reward_components"]["combined"] == 0
print(good["completion"])
print(good["reward_components"])
```

## 2　从最后一个动作往前推

令 $d_t$ 表示动作后是否结束。广义优势估计（GAE）的递推式是

$$\delta_t=r_t+\gamma(1-d_t)V_{t+1}-V_t,$$
$$A_t=\delta_t+\gamma\lambda(1-d_t)A_{t+1}.$$

本课设 $\gamma=\lambda=1$。最后一个有效动作拿到整条回答的奖励。提示位置与补齐位置都不计入回报。达到生成上限时，该条轨迹结束并按失败计分。

下面的玩具样本包含一个提示位置、三个动作、一个补齐位置。价值来自更新前的策略，计算优势时固定。

```python
# 五列依次是提示、三个动作、补齐。只有第三个动作同时收到奖励和终止标记。
reward = torch.tensor([[0., 0., 0., 1., 0.]], device=device)
values = torch.tensor([[0., .2, .5, .9, 0.]], device=device)
mask = torch.tensor([[0, 1, 1, 1, 0]], dtype=torch.bool, device=device)
done = torch.tensor([[0., 0., 0., 1., 0.]], device=device)
```

### 练习 1　实现单段轨迹的 GAE 递推

从右向左推：末动作优势为 1 − 0.9 = 0.1；前一个动作的误差为 0.9 − 0.5 = 0.4，加上 0.1 得 0.5；再往前是 0.8。把各自旧价值加回去，三个动作的回报都应为 1。

```python
def gae(reward, values, done, mask, gamma=1., lam=1.):
    out = torch.zeros_like(values)
    future = torch.zeros_like(values[:, 0])
    next_v = torch.zeros_like(future)
    for t in reversed(range(values.shape[1])):
        # done 切断跨轨迹的未来价值；mask 另行排除提示和补齐，二者不能互换。
        keep = 1 - done[:, t]
        delta = reward[:, t] + gamma * keep * next_v - values[:, t]
        future = (delta + gamma * lam * keep * future) * mask[:, t]
        out[:, t] = future
        # 更新顺序很重要：先用下一步的价值算完本步误差，再供左侧动作使用。
        next_v = values[:, t] * mask[:, t]
    return out
```


```python
adv = gae(reward, values, done, mask)
# 分别验证递推结果和回报恒等式。只检查末动作，会漏掉未来奖励未传回的错误。
expected, returns = compute_gae(reward, values, done, mask)
torch.testing.assert_close(adv, expected)
torch.testing.assert_close(returns[mask], torch.ones(3, device=device))
torch.testing.assert_close(adv, torch.tensor([[0., .8, .5, .1, 0.]], device=device))
print("优势", adv, "回报", returns)
```

## 3　限制策略更新

令 $\rho=\exp(\log\pi_\theta-\log\pi_{\mathrm{old}})$。在每个动作上比较原始目标和截断目标，取较小值。优化器最小化损失，因此对结果取负。试着比较正、负优势下截断发生的方向。
### 练习 2　计算截断后的策略损失

三个有效动作的概率比分别是 1.6、0.6、1.0，优势分别是 1、−1、0.5。逐项取较小值后得到 1.2、−0.8、0.5，所以损失为 −0.3。负优势的例子解释了为什么不能先对概率比一律截断再乘优势。

```python
def clipped_loss(old, new, adv, mask, eps=0.2):
    ratio = (new - old).exp()
    # 不要对优势取绝对值：负优势乘上较大的比率，会得到更小的目标值。
    surrogate = torch.minimum(ratio * adv, ratio.clamp(1-eps, 1+eps) * adv)
    return -surrogate[mask].mean()
```


```python
old = torch.full_like(values, -2.0)
# 在对数域加上 log(概率比)，还原到概率域就是乘以对应的比率。
new = old + torch.tensor([[1., 1.6, .6, 1., 1.]], device=device).log()
signed = torch.tensor([[0., 1., -1., .5, 0.]], device=device)
policy = clipped_loss(old, new, signed, mask)
torch.testing.assert_close(policy, ppo_clip_loss(old, new, signed, mask)["policy_loss"])
torch.testing.assert_close(policy, policy.new_tensor(-0.3))
# 负优势下，错误地提高动作概率应受到完整惩罚，不能被截断掩盖。
wrong_way = clipped_loss(old, old + old.new_tensor(1.6).log(), -torch.ones_like(old), mask)
torch.testing.assert_close(wrong_way, policy.new_tensor(1.6))
print("策略损失", policy.item(), "价值损失", value_loss(values, returns, mask).item())
```

## 4　连接真实模型

训练实现 `utils.ppo` 在同一个主干上增加线性价值头。采样完一批后固定旧价值和旧策略概率，先对整批有效动作的优势做标准化，再按小批次更新。价值损失系数为 0.05。规则名称所在 token 的策略权重为 4，价值损失继续使用原始回答掩码。这里没有额外的参考模型 KL 惩罚。
## 单卡实操 · 在昇腾上用 PPO 更新策略与价值头

把动作空间限制为简解或详解的首 token，温度设为 4，从当前策略抽取 8 个动作。选择简解得 1 分，其余得 0 分。单步回报等于即时奖励，优势等于回报减去旧价值。这个小实验只检查策略和价值头的更新。正式实验使用 Equation 整条回答的规则奖励。

**怎样读输出：** 返回的 rewards 是八次首 token 选择的得分。value_loss 衡量旧价值与这些回报的差距，不能把它解读为 Equation 正确率。

```python
from utils.ascend_labs import online_step
# 本格只采样一次并更新一次。更新前新旧概率相同，截断方向要看上面的手算反例。
result = online_step(model_path, "ppo")
assert result["updated"] and result["value_loss"] >= 0
print(result)
```

## 回顾

正式 PPO 在 910B2 上保留 FP32 价值头，采样完成后冻结行为概率，再计算优势。

[上一章 · 用偏好数据学习简解](04_DPO.md)　·　[下一章 · 用 GRPO 比较同题回答](06_GRPO.md)
