# Qwen3-0.6B 后训练实践 · Linux 昇腾 910B2

## 本节导读

同一道题，微调后新增的正确答案能否抵消原来答对、后来答错的题？我们用相同的 181 道题比较基座和 SFT。先读[项目页](./index.md)了解运行条件。默认 Run All 只做 CPU 演示，无需权重、题库和加速卡。

### 1. 选择阶段

从当前项目目录启动内核。正式运行前，在本地 `project_config.yaml` 中指定唯一的 `run_label` 和相对路径。以下开关只选动作，不改实验参数。

| RUN_STAGE | 运行前需要什么 | 怎么看结果 |
|---|---|---|
| `contract_check` | Python、PyTorch、PyYAML | 两组优势；不产生正式成绩 |
| `prepare` | 完整题库、已修改标签的私有配置 | 登记 `experiment/protocol.json` |
| `smoke` | 已登记、模型校验通过、目标单卡空闲 | 检查 `experiment/probe.json` 中的损失、梯度和参数变化 |
| `train` | 同标签下的探测已通过 | 从 `experiment/state.json` 看进度；完成后有 `report.json` |
| `close` | 已完成的报告和原始作业记录 | 查阅 `decision.json`，逐类复核新增与丢失 |

每次只改下一格的阶段名，再从头运行。任何阶段都会先执行 CPU 算例，后续只有选中的阶段才会启动。正式实验前先读[下载与校验模型](./README.md)，切换标签或环境后重新登记。

```python
RUN_STAGE = "contract_check"
```

### 2. 检查配置和算法

两组各四条回答，第一组有对有错，第二组全部正确。看看组内标准化后的学习信号有什么区别。

第一组均值和总体标准差都是 0.5，所以 0 分对应约 −1，1 分对应约 1。第二组标准差为零，四条优势都为零。这里的 `pending` 表示还没有做正式评测。

```python
from pathlib import Path
import subprocess
import sys

# 从当前目录向上查找仓库根，再锁定本项目。两个硬件版本都叫 utils，不能混用。
project = next(d for d in (Path.cwd(), *Path.cwd().parents)
               if (d / "benchmarks").is_dir() and (d / "tools").is_dir()) / "05_Integrated_Projects_and_Decisions/open_practice/X03_qwen3_post_training_ascend_910b2"

def course(action):
    # 使用当前内核的解释器和独立进程。子进程失败时停在本格，不继续执行下一阶段。
    # 子进程直接继承的输出可能只出现在 Jupyter 服务器终端。逐行转发，长任务也能看到进度。
    cmd = [sys.executable, "-X", "utf8", "-u", "-m", "utils.course", action]
    with subprocess.Popen(cmd, cwd=project, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          encoding="utf-8", errors="replace") as proc:
        for line in proc.stdout:
            print(line, end="", flush=True)
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, cmd)

course("contract_check")
```

### 3. 核验输入

选择 `prepare` 会核对题单、切分和教师样本，并冻结源码与配置。准备本地模型后，`smoke` 验证设备并执行一次独立的 LoRA 更新。

`prepare` 不需要加载模型。探测通过时，`tokens`、`grad_norm` 和 `max_delta` 应大于零；这表示监督位置存在、梯度可用且 LoRA 参数确实改变，不代表模型答题能力提升。

```python
# 先拒绝拼错的阶段名，避免所有分支都跳过却误以为实验已完成。
if RUN_STAGE not in {"contract_check", "prepare", "smoke", "train", "close"}:
    raise ValueError(RUN_STAGE)
if RUN_STAGE in {"prepare", "smoke"}:
    course(RUN_STAGE)
```

### 4. 训练与评测

仅在完成同一标签的探测后选择 `train`。DPO、PPO 和 GRPO 按各自的资格条件执行，暂停后沿用同一标签恢复。

窗口用尽时记录 `paused`，命令返回非零退出码，Notebook 会停在本格。先用 `python -m utils.course status` 查看进度。仅在确认为暂停且配置未变时继续 `train`；显存超限或工作进程失败应先查日志。

```python
# 只有显式选择 train 才占用训练窗口。重复运行前先检查上一个窗口的状态。
if RUN_STAGE == "train":
    course("train")
```

### 5. 复核结果

选择 `close`，按题号重新打分，检查每类题的新增与丢失，核对显存记录和产物指纹。

例如某类原来答对 {a, b}，后来答对 {b, c}：新增 c，丢失 a，净变化为 0。三类净变化合计至少 +1 且各类不退步才通过默认门槛。该结论只比较基座与 SFT，不替 DPO、PPO、GRPO 作选择。

```python
# 用原始回答重新计分；报告中的均值本身不能证明两次用的是同一批题。
if RUN_STAGE == "close":
    course("close")
```

### 6. 判断与回退

默认要求 SFT 总正确数至少增加 1 道且各类不退步。只有本次数据和资源记录完整时才可采纳。未达门槛则保留基座；缺记录时继续补测。不能把课堂演示或其他平台的成绩算入本次测试。

## 相关阅读

[运行说明](./docs/RUN.md) · [八章练习](./docs/EXERCISES.md) · [原始实验解读](./docs/RESULTS.md)
