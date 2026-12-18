# X03 · 用 Qwen3-0.6B 学习后训练

[项目简介与判断标准](./index.md) · [环境与运行说明](./docs/RUN.md) · [数据卡](./data/README.md) · [16 项练习索引](./docs/EXERCISES.md)

如果你熟悉 Python、张量和交叉熵，可以先运行[项目 Notebook](./Qwen3_Post_Training_Ascend_Project.ipynb)。默认示例用两组奖励演示：一组全对时，为什么模型可能没有梯度信号？

## 选一条学习路线

| 目标 | 入口 | 需要模型吗 | 看到什么算完成 |
|---|---|---|---|
| 看懂组内优势 | 项目 Notebook 默认阶段，或 `python -m utils.course contract_check` | 不需要，CPU 即可 | 第二组全对，四个优势均为零；`pending` 不是报错 |
| 逐章练习 | 在项目目录打开 `python -m jupyter lab`，或运行下方批处理命令 | 需要，单卡 910B2 实操会加载本地模型 | 批处理输出 `"passed": 8` 与 `"checks": 16` |
| 完整训练与验收 | 按[运行说明](./docs/RUN.md)逐阶段执行 | 需要，使用单卡 910B2 | 查看本次标签下的 `decision.json`，不要用历史实验代替 |

## 快速开始

在本项目目录（含 `utils/` 和 `project_config.example.yaml`）打开终端。请保留完整仓库结构，X02 和 X03 共用仓库根目录下的 `benchmarks/project_inputs/qwen3_post_training/`。**数据集已包含，无需另行下载；模型权重不随仓库提供。** 数据来源、切分及使用条件见[数据卡](./data/README.md)。

八章练习需要一张昇腾 910B2 和本地模型。先按[环境说明](./docs/RUN.md)加载 CANN 9.0.0，在 Linux 上确认只暴露一张卡，沿用平台分配的卡号。

```bash
python3 -m pip install --index-url https://pypi.tuna.tsinghua.edu.cn/simple uv
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install --default-index https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt
python ../../../tools/environment_preflight.py --profile PT-RL-ASCEND-910B2 --native-bf16
python -m utils.course check
```

数据检查会校验 15 个文件的 SHA-256，正常时输出 `"pairs": 128` 和 `"online": 192`。

## 下载 Qwen3-0.6B

从国内[魔搭 ModelScope](https://modelscope.cn/models/Qwen/Qwen3-0.6B)下载固定版本。已有完整模型时可以跳过第一行，只做离线校验。

```bash
uvx --python 3.12 --default-index https://pypi.tuna.tsinghua.edu.cn/simple --from modelscope-hub==0.7.3 modelscope download Qwen/Qwen3-0.6B --revision 09b42cad3d112e832108974449ccb5e8e0f5b5d1 --local-dir ./model/Qwen3-0.6B
python -m utils.course check-model
```

看到 `"verified_files": 7` 表示权重和分词器与课程清单一致。若提示缺文件，检查 `model.safetensors`、`config.json` 和 `tokenizer.json` 是否直接位于 `./model/Qwen3-0.6B/`。Git 仅保留 `model/.gitkeep`。两种设备共用已有模型时，可在私有配置中把 `paths.model` 改为相对路径。

## 八章练习

以下命令使用当前 Python 环境，默认无需创建私有配置。正式训练需要另设唯一的 `run_label`，步骤见[运行说明](./docs/RUN.md)。

```bash
python -m utils.course notebooks
```

脚本逐章启动独立 Python 内核，保留每章的输出副本和 `summary.json`。它不改写课程原件，也不启动正式训练。手动运行时按顺序执行每一格，换章前关闭原内核。

默认输出位于 `../../../benchmarks/results/X03_qwen3_post_training_ascend_910b2/lessons/notebooks-*/`，设置私有标签后，目录中的 `lessons` 替换为该标签。失败时先看 `summary.json` 中对应章节的 `failure`，再打开同目录的执行副本定位出错单元格。

练习格已经给出参考实现。建议先读题、手算一个小例子，再运行紧随其后的检查格。修改自己的练习副本不会改变正式训练；两个项目的 `utils/` 优先加载硬件实现，其余算法来自仓库的 `tools/qwen3_post_training/`。

## 章节目录

| 章节 | 课堂任务 | 完成后可以回答的问题 |
|---|---|---|
| [00　建立可信的基线](00_Baseline_Diagnosis.ipynb) | 执行 BF16 自检、生成回答前缀并复核评分 | 被截断的答案该怎样计分？ |
| [01　从题面生成训练数据](01_Synthetic_Data_Engineering.ipynb) | 核验教师数据并将批次送入 NPU | 多条规则能否导出同一个答案？ |
| [02　逐步改写提示词](02_Prompt_Engineering.ipynb) | 核对 P0–P5，在 NPU 上生成 P0 与 P5 | 如何检查示例是否引入泄漏？ |
| [03　监督微调](03_SFT.ipynb) | 执行一次真实的 LoRA 参数更新 | 哪些 token 会产生梯度？ |
| [04　直接偏好优化](04_DPO.ipynb) | 冻结 Qwen3 并训练首 token 格式头 | 怎样区分偏好变化与推理能力变化？ |
| [05　近端策略优化](05_PPO.ipynb) | 采样首 token 并更新策略与价值头 | 末端奖励怎样影响前面的动作？ |
| [06　组相对策略优化](06_GRPO.ipynb) | 同题采样八次并检查零方差组 | 为什么全部答对也可能没有学习信号？ |
| [07　组织实验与验收](07_Eight_Hour_Experiment.ipynb) | 核查 HBM 记录和逐题变化 | 平均分不变时，模型可能丢掉了哪些题？ |

## 资料与来源

本实践改编自 [Qwen3 后训练课程](https://github.com/lujunlin-cn/Qwen3-experiment/tree/f67a1b8d2e18b43f58fce70ba417a730ccc712be)，复用其题单协议、算法练习和评分代码，改为统一配置与配对验收。昇腾版本改用 torch-npu、动态缓存和分批梯度累积。 [实验解读](./docs/RESULTS.md)只用于理解历史评价方法。

## 延伸阅读

[Qwen3-0.6B 模型卡](https://huggingface.co/Qwen/Qwen3-0.6B) · [LoRA](https://arxiv.org/abs/2106.09685) · [DPO](https://arxiv.org/abs/2305.18290) · [PPO](https://arxiv.org/abs/1707.06347) · [GAE](https://arxiv.org/abs/1506.02438) · [DeepSeekMath 中的 GRPO](https://arxiv.org/abs/2402.03300)
