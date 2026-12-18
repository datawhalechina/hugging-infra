# X03 · Linux 单卡昇腾 910B2 运行说明

[项目页](../index.md) · [八章课程](../README.md) · [配置模板](../project_config.example.yaml)

## 环境

在 **X03 项目目录** 打开终端，以下路径均以这里为起点。共享代码位于仓库的 `tools/qwen3_post_training/`，请保留完整仓库结构。Notebook 不会安装包或更换驱动。开始正式训练前关闭其他占卡内核。

先在 Linux ARM64 或 x86_64 的匹配镜像加载 CANN 9.0.0、驱动、固件和算子包。用 `npu-smi info` 确认设备；平台已隔离单卡时沿用映射，否则在启动 Python 之前用 `ASCEND_RT_VISIBLE_DEVICES` 指定分配的一张卡。进程内编号为 `npu:0`。

```bash
python3 -m pip install --index-url https://pypi.tuna.tsinghua.edu.cn/simple uv
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install --default-index https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt
uv pip check
python ../../../tools/environment_preflight.py --profile PT-RL-ASCEND-910B2 --native-bf16
```

只看入口示例时使用已有的 Python 3.12、PyTorch、PyYAML 和 Jupyter 即可。运行 `python -m utils.course contract_check` 或 `python -m jupyter lab`。示例中第一组优势约为 `[-1,1,-1,1]`，第二组全零。

## 模型、题库与配置

共享题库已随仓库提供。按[课程 README](../README.md)下载并校验模型，默认路径为 `./model/Qwen3-0.6B/`。仅正式训练需要从模板创建私有配置；在 `project_config.yaml` 里设置唯一的 `run_label`（最多 40 个字符，字母或数字开头，可含下划线和短横线）。已有配置时跳过复制步骤。

```bash
cp -n project_config.example.yaml project_config.yaml
python -m utils.course check-model
python -m utils.course check
python -m unittest discover -s tests
```

已有模型时也可把 `paths.model` 指向包含权重文件的相对目录。魔搭和 Hugging Face 的版本号不同，程序核对七个文件的 SHA-256。数据检查应得到 128 对偏好记录与 192 道在线题。缺文件先检查工作目录、配置和换行符，不要改校验值。

## 运行与恢复

```bash
python -m utils.course prepare
python -m utils.course smoke
python -m utils.course train
python -m utils.course close
```

也可直接运行 `python -m utils.course full`，按上述顺序执行一个训练窗口。已激活环境后也可执行 `bash run_full.sh`。 `smoke` 检查损失、梯度和 LoRA 权重变化，不保存课堂权重。训练默认每次 8 小时，时间到时标记 `paused`，不会生成成功报告；使用同一配置重新执行 `train`，再执行 `close`。用 `python -m utils.course status` 查看进度。

源代码、依赖、模型、标签或冻结配置改变时重新登记。内存保护或工作进程失败时先检查对应的 `worker.log` 和 `guard.json`，排除冲突后换新标签。运行文件均位于 `../../../benchmarks/results/X03_qwen3_post_training_ascend_910b2/<run_label>/`：`stages/` 记录本次环境、耗时和失败原因；`experiment/` 保存输入指纹、作业、检查点和报告；`decision.json` 只判断基座与 SFT 的同题比较。不要提交本机配置、日志、缓存或模型。

NPU 训练采用动态 KV 缓存。SFT 微批为 2，按样本数累加梯度。第 05、06 章的课堂动作仅为两个首 token，正式在线训练才生成完整回答。

### 如何处理停止或暂停

先运行 `python -m utils.course status`。核对 `label` 后再看 `phase`；`jobs` 包含未完成作业，`completed_jobs` 才是已完成数。

| 状态 | 含义和下一步 |
|---|---|
| `not_started`、`prepared`、`probed` | 分别从 `prepare`、`smoke`、`train` 继续 |
| `paused` | 训练窗口已用尽，退出码为 2。原配置执行 `train`；上一窗口未完成的作业会重跑 |
| `completed` | 已有训练报告，执行 `close` 重新对照原始回答；验收前不要移动作业文件 |
| `gravity_floor_failed` | 没有合格的 SFT 候选，执行 `close` 记录 `reject`，不生成虚构的最终分数 |
| `worker_failed` 或内存保护中止 | 先看出错作业的日志和设备记录，排除问题后换标签重跑 |

`status` 读取的是磁盘记录，不是实时心跳。看见 `running` 或 `in_progress` 时先核对原终端。重复 `close` 不会覆盖不同的旧结论。默认质量门槛按每类净增益判断：若某类新增 2 题、丢失 1 题，该类净增 1，仍要报告丢失的题目。

## 实验阶段

1. **基线和提示**。在 24 道题上比较 P0–P5，结果写入 `prompt_summary.json`。
2. **监督微调**。12 段使用不同的教师记录，每段 148 步。按开发题表现选点，另行检查 Gravity 和 Equation 的准备情况。
3. **偏好学习**。保留 SFT 权重，训练首 token 的格式选择头。分别审查单次生成和额外采样路径。只有在开发题保住原正确题并缩短全题与共同正确题均长的路径才进入最终比较。
4. **在线学习**。资格题达到 12/40 且采样出现有效奖励后，分别从 SFT 开始 PPO 与 GRPO。每条分支 8 轮，每轮 24 道 Equation 题，每题 8 份回答。首轮共享同一批真实采样，随后使用各自的当前策略。
5. **最终对照**。选点写入 `selection.json`。每个作业的详细记录保存在 `jobs/`。汇总见 `report.json`，其中 `correct_ids` 保存各题型答对的题号，`single` 和 `pool` 分别表示进入最终评价的两种 DPO 路径。没有合格检查点时查看 `state.json` 中的停止原因。
