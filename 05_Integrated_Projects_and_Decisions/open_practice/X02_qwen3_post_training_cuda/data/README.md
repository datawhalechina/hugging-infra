# 数据卡

[课程目录](../README.md) · [第 01 章](../01_Synthetic_Data_Engineering.ipynb)

原始题目来自 Kaggle 的 [NVIDIA Nemotron Model Reasoning Challenge](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge)。课程使用公开训练文件。课程的验证集与保留测试集都从这份训练文件划出，未使用赛事隐藏测试集。原始数据及衍生样本的使用和再分发受[赛事规则](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/rules)约束。使用或再分发前请核对数据来源和适用条件，课程代码的许可不覆盖数据。

## 共享题库

X02 和 X03 共用仓库根目录下的 `benchmarks/project_inputs/qwen3_post_training/`。该目录包含下面列出的 15 个数据文件和一份 `manifest.json`，不需要另行下载数据集。保留完整仓库结构，在任一项目目录执行 `python -m utils.course check` 即可校验文件、切分、偏好对和训练题。若报错，请恢复原始文件，不要自行更新校验值。

## 从原题到训练输入

| 路径 | 数量 | 内容与用途 |
|---|---:|---|
| `train.csv` | 9,500 | 原始公开训练文件，含课程范围外的题型 |
| `real_cleaned.csv` | 3,905 | Roman 1,576 道、Gravity 1,597 道、Equation 732 道 |
| `splits/` | 3,123 / 391 / 391 | 按顺序为训练、验证、保留测试 |
| `real_train_traces.jsonl` | 2,943 | 经过筛查的真实训练轨迹，供核查和扩展使用 |
| `sft.jsonl` | 22,272 | 逐段排列的监督样本，含原题和合成题 |
| `dpo.jsonl` | 256 | 128 道训练题，每道各一份简解和详解 |
| `online.jsonl` | 192 | 88 道真实训练题和 104 道重采样的 Equation 题 |
| `panels/` | 见下表 | 用于提示对照、选点、资格检查和最终评价的题目 |

读取题目与答案时使用字符串。JSONL 每行一条记录，文本编码为 UTF-8。`manifest.json` 给出文件 SHA-256，换行符变化也会导致指纹变化。模型分词器的输出编号与长度属于训练样本，分词器需随模型下载。

## 教师样本

| 题型 | 直接使用原题 | 重新采样 | 总数 |
|---|---:|---:|---:|
| Roman | 407 | 361 | 768 |
| Gravity | 1,093 | 5,051 | 6,144 |
| Equation | 271 | 15,089 | 15,360 |
| 合计 | 1,771 | 20,501 | 22,272 |

合成记录保留 `parent_train_id`。Roman 重抽查询数，Gravity 重抽时间和重力常数并根据舍入后的观测重新拟合，Equation 保留训练题中的符号关系、重抽操作数并检查末答是否唯一。相同来源题可以产生多条记录。这些数据共享结构先验，样本数不能当成独立人工题目的数量。

`sft.jsonl` 保留 12 个训练分段的原顺序，每段 1,856 份。`completion` 是可见监督文本。`dpo.jsonl` 按 `sample_id` 配对，`style` 标记简解与详解。两侧都要通过正式末答和独立过程核验。`online.jsonl` 保存题面及评分所需标签，策略训练时必须重新采样，不能把历史回答冒充当前策略轨迹。

## 如何避免泄漏

| 题单 | 数量 | 使用阶段 |
|---|---:|---|
| `preview` | 24 | 每类 8 道验证题，共用 P0–P5 对照 |
| `development` | 48 | 从训练集预留的 16 道 Gravity 和 32 道 Equation |
| `tune` | 72 | 前两份题单的并集，只用于选点 |
| `gravity_confirmation` | 40 | 额外检查 Gravity，不用于选点 |
| `online_qualification` | 40 | 独立检查 Equation 是否具备在线训练条件 |
| `final` | 181 | 48 道 Roman、80 道 Gravity 和 53 道 Equation 验证题 |

选点不会读取最终题的成绩。固定验证题在课程研发期间多次使用过，适合课堂同题比较。保留测试集不参与拟合、调参或本课成绩报告。
