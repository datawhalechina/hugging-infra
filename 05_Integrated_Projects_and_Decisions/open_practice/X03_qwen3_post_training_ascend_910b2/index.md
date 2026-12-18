# X03 · Qwen3-0.6B 后训练实践（昇腾 910B2）

> 项目类型：开放实践　运行环境：Linux 单卡昇腾 910B2，`PT-RL-ASCEND-910B2`

## 项目问题

一次监督微调让模型多答对了几道题，又丢掉了哪些原来能答对的题？在固定的 Roman、Gravity 和 Equation 三类题上，比较同一基座与低秩适配器（LoRA）微调后的模型。再用偏好与在线学习分支观察回答长度、奖励和过程正确性。只对这组题单与本次单卡运行作判断。

## 实验设计

| 项目 | 设定 |
|:---|:---|
| 基线与候选 | Qwen3-0.6B 基座与监督微调（SFT）配对比较；DPO、PPO、GRPO 是独立分析项 |
| 工作负载 | [数据卡](./data/README.md)：训练、验证、保留测试各 3123、391、391 道。最终 181 道来自验证集，不用保留测试集选点 |
| 控制变量 | 模型七文件 SHA-256、数据清单和冻结题单；评测种子 4217，训练种子 17011；关闭思考模式 |
| 环境 | Linux 单卡昇腾 910B2；CANN 9.0.0，PyTorch 2.10.0+cpu 和 torch-npu 2.10.0；Transformers 5.5.4，PEFT 0.21.2 |
| 正确性门槛 | 同题逐一重新评分。默认 SFT 总正确数至少多 1 道，每类正确数均不得减少。截断计错 |
| 资源预算 | 每次训练窗口 8 小时；初始占用须低于 8 GiB，采样峰值须低于 56 GiB。采样不能证明瞬间峰值 |

## 运行入口

先看[环境与运行说明](./docs/RUN.md)，再打开[项目 Notebook](./Qwen3_Post_Training_Ascend_Project.ipynb)。默认 Run All 只在 CPU 上验证组内奖励归一化，不读取题库或模型。题库已随仓库提供。按 README 下载模型后再学习[八章课程](./README.md)，或按 `prepare → smoke → train → close` 启动正式实验。不要把两个项目装进同一个环境。

## 结果与判断

在仓库的 `benchmarks/results/X03_qwen3_post_training_ascend_910b2/<run_label>/` 查看阶段记录、`experiment/report.json` 和 `decision.json`。核对通过且达到门槛为 `accept`，证据有效但分数未达标为 `tune`；没有合格 SFT 检查点为 `reject`，未跑完为 `pending`。文件或哈希异常时停止，不采纳候选，保留原始记录和基座。

原独立版已在焕新社区一张 910B2 上执行八章、16 项检查、BF16 前反向和一次 LoRA 更新。[历史成绩](./docs/RESULTS.md)来自 RTX 5090，不是昇腾成绩。 本次 Part 05 版本的整轮训练结论为 `pending`。

## 相关阅读

[后训练专题](../../../topic_discussion/post_training_optimization/intro.md)介绍各训练方法；[MiniMind 项目](../../02_Post_Training_Delivery/index.md)比较全参和 LoRA。本实践使用独立的题单、评价方法和模型，不依赖前述项目的运行产物。
