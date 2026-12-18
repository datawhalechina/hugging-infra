# 04 · 用昇腾训练 DPO 格式头

从已核验的长短解答中选一对，提取冻结模型的最后一个提示向量。只更新两行格式头参数，检查偏好损失是否下降。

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

## 1　什么样的回答可以配成一对

每道训练题来自同一个提示。求解器生成简解和详解，独立核验器重新计算贡献项、累计值、两个总和、重力常数和末答。只接受正常结束、末答正确且过程核验通过的回答。两份回答都保留推导，简解省去重复的算式标签。

短回答记为 chosen，长回答记为 rejected。长度包含 EOS。下面的 token 编号已经用指定版本的 Qwen3 分词器生成。

```python
from statistics import median
import torch
import torch.nn.functional as F
from utils.course_protocol import ROOT, TASKSET, read, read_rows
from utils.teaching_evaluation import compression_pairs
from utils.dpo import dpo_loss

cfg = read(ROOT / "configs/course.json")["dpo"]
raw = read_rows(TASKSET / "dpo.jsonl")
# 重算每份回答的过程和末答，不把文件里已有的 correct 标记直接当作训练资格。
pairs, audit = compression_pairs(raw, cfg)
print("通过过程核验", audit["proof_passed"], "偏好对", len(pairs))
for key in ("chosen", "rejected"):
    print(key, pairs[0][key]["completion"], sep="\n")
```

### 练习 1　检查长度差是否同时满足两个门槛

两道门槛要同时满足：至少少 64 个 token，且相对详解至少少 20%。例如 320 变成 256 恰好过线；1,000 变成 900 虽少了 100 个，却只省了 10%。

```python
def long_enough(short, long):
    gap = long - short
    # 分母是原来的长回答，不是简解。边界取等号，避免漏掉刚好达标的样本。
    return gap >= 64 and gap >= 0.20 * long
```


```python
assert long_enough(256, 320)
assert not long_enough(257, 320)
assert not long_enough(900, 1000)
# 对比已分词的长度，而非可见字符数；两侧采用相同的 EOS 口径。
lens = [(len(p["chosen"]["completion_token_ids"]), len(p["rejected"]["completion_token_ids"]))
        for p in pairs]
assert len(lens) == 128 and all(long_enough(*x) for x in lens)
print("简解与详解的长度中位数", [median(col) for col in zip(*lens)])
```

## 2　相对于参考策略，模型更偏好哪份回答

对同一提示 $x$，记 $s$ 为简解，$l$ 为详解。策略和冻结参考策略对同一条回答的对数概率差为

$$r(y)=\log\pi_\theta(y\mid x)-\log\pi_{\mathrm{ref}}(y\mid x).$$

标准 DPO 损失为 $-\log\sigma(\beta[r(s)-r(l)])$。序列对数概率对回答位置求和，包含 EOS，忽略提示。策略初始与参考相同时，两个差值都为零，损失为 $\log 2$。
### 练习 2　用稳定的对数 sigmoid 计算 DPO 损失

四个参数按“当前简解、当前详解、参考简解、参考详解”排列。若当前简解的对数概率增加 2，详解降低 1，偏好差就增加 3。先预测损失应上升还是下降，再看梯度方向。

```python
def preference_loss(ps, pl, rs, rl, beta=0.3):
    # 先减去各自的参考值，再比较两条回答；logsigmoid 可避免先算概率再取对数的数值问题。
    margin = (ps - rs) - (pl - rl)
    return -F.logsigmoid(beta * margin).mean()
```


```python
ps = torch.tensor([-70.0], requires_grad=True, device=device)
pl = torch.tensor([-90.0], requires_grad=True, device=device)
# 固定参考分支；若梯度也流回参考值，两个相同的计算路径会互相抵消。
rs, rl = ps.detach(), pl.detach()
loss = preference_loss(ps, pl, rs, rl)
torch.testing.assert_close(loss, torch.tensor(2., device=device).log())
assert preference_loss(ps+2, pl-1, rs, rl) < loss
torch.testing.assert_close(preference_loss(ps+2, pl-1, rs, rl),
                           dpo_loss(ps+2, pl-1, rs, rl, beta=0.3)["loss"])
loss.backward()
assert ps.grad.item() < 0 < pl.grad.item()
print("梯度", ps.grad.item(), pl.grad.item())
```

## 3　只训练格式选择时，损失如何简化

本课简解与详解的第一个 token 不同。冻结 SFT，只在首次预测时给这两个 token 分别加上可学习的分数。两份回答的提示相同，首步归一化项做差后消失。对于同一条固定回答，后续每一步的策略与参考概率相同，相关项也抵消。设 $h$ 是归一化的提示末位置隐状态，就只需计算

$$-\log\sigma\big(\beta(w_s-w_l)^\top h\big).$$

这是对策略参数的限制。更新整个 LoRA 时，后续条件概率会改变，需要计算完整序列损失。

```python
from utils.course_format_dpo import pair_inputs, pair_loss, offsets

prompts, token_ids = pair_inputs(pairs)
print("两种起始 token", token_ids)
# 二维向量 (3,4) 归一化后是 (0.6,0.8)。用单位矩阵做格式头，便于对照两种损失。
hidden = torch.tensor([[3., 4.]], device=device)
weight = torch.tensor([[1., 0.], [0., 1.]], requires_grad=True, device=device)
a, b = offsets(hidden, weight).unbind(-1)
torch.testing.assert_close(pair_loss(hidden, weight, 0.3),
                           preference_loss(a, b, torch.zeros_like(a), torch.zeros_like(b)))
```

## 4　用反例检验压缩

设查询时刻为 $q$，模型给出的距离为 $D$。用 $D(t_i/q)^2$ 反推每个观测时刻的距离。若绝对误差之和除以观测距离之和不超过 0.008，就接受该候选。这个筛选器只看题面、候选原文和结束状态。它用到了本题的物理定律，不能替代过程核验。

下面是人工构造的小例子。生产实验每题最多检查 6 个已生成的候选，全部失败时使用单次 SFT 备用回答。

```python
from utils.gravity_consistency import first_consistent
question = ("For t = 1s, distance = 5 m\nFor t = 2s, distance = 20 m\n"
            "Now, determine the falling distance for t = 3s given d = 0.5*g*t^2.")
# 第一份数值偏差过大；第二份虽然数值正确却被截断。只有第三份能交付。
candidates = [(r"\boxed{46}", "stop"), (r"\boxed{45}", "length"), (r"\boxed{45}", "stop")]
idx, residuals = first_consistent(question, candidates, 0.008)
assert idx == 2
print("入选序号", idx + 1, "各候选偏差", residuals)
```

## 单卡实操 · 用昇腾训练 DPO 格式头

用第一个偏好对的真实提示提取 BF16 特征，将最后一个位置转成 FP32，执行一次 SGD 更新。本章为方便独立运行直接冻结基座。正式实验会先加载选出的 SFT 适配器，并用全部 128 对样本训练。

**怎样读输出：** 初始损失约为 0.693，更新后应下降。这只是同一条训练样本上的检验，保持正确率和节省生成量要在独立题单上分别验证。

```python
from utils.ascend_labs import format_step
# 零初始化格式头时两个偏移量都为零；对同一对样本更新后，简解相对分数应提高。
result = format_step(model_path, prompts[0], cfg["beta"])
assert result["after"] < result["before"]
print(result)
```

## 回顾

格式头偏好和筛选带来的收益要分开评价。

[上一章 · 用监督微调学习解题过程](03_SFT.md)　·　[下一章 · 用 PPO 学习估计回报](05_PPO.md)
