# 参考实现与练习位置

每章有两处算法练习和一处昇腾单卡实操。第 00 至 07 章的设备自检单元格 ID 以 `-npu` 结尾，单卡实操以 `-lab` 结尾。参考实现的单元格标签为 `solution`，紧接着的验证标签为 `check`。下表使用稳定的单元格 ID。制作练习版时可以保留函数签名和断言，将函数体替换成 `raise NotImplementedError`。正式训练从 `utils/` 读取算法，不依赖单元格的序号。

| 章节 | 练习 | 实现 ID | 验证 ID |
|---|---|---|---|
| [00](../00_Baseline_Diagnosis.ipynb) | 1　检查不同集合之间是否有重复题号 | `lesson-00-04` | `lesson-00-05` |
| [00](../00_Baseline_Diagnosis.ipynb) | 2　实现带结束状态的评分入口 | `lesson-00-08` | `lesson-00-09` |
| [01](../01_Synthetic_Data_Engineering.ipynb) | 1　拟合全部观测，最后再舍入 | `lesson-01-04` | `lesson-01-05` |
| [01](../01_Synthetic_Data_Engineering.ipynb) | 2　区分唯一末答和唯一规则 | `lesson-01-11` | `lesson-01-12` |
| [02](../02_Prompt_Engineering.ipynb) | 1　找出相邻提示之间新增的文本 | `lesson-02-04` | `lesson-02-05` |
| [02](../02_Prompt_Engineering.ipynb) | 2　对照训练题号和验证题号 | `lesson-02-08` | `lesson-02-09` |
| [03](../03_SFT.ipynb) | 1　保留回答与 EOS 的监督信号 | `lesson-03-05` | `lesson-03-06` |
| [03](../03_SFT.ipynb) | 2　计算每条回答等权的交叉熵 | `lesson-03-09` | `lesson-03-10` |
| [04](../04_DPO.ipynb) | 1　检查长度差是否同时满足两个门槛 | `lesson-04-04` | `lesson-04-05` |
| [04](../04_DPO.ipynb) | 2　用稳定的对数 sigmoid 计算 DPO 损失 | `lesson-04-08` | `lesson-04-09` |
| [05](../05_PPO.ipynb) | 1　实现单段轨迹的 GAE 递推 | `lesson-05-06` | `lesson-05-07` |
| [05](../05_PPO.ipynb) | 2　计算截断后的策略损失 | `lesson-05-10` | `lesson-05-11` |
| [06](../06_GRPO.ipynb) | 1　计算每组优势并处理零方差 | `lesson-06-05` | `lesson-06-06` |
| [06](../06_GRPO.ipynb) | 2　把回答级优势广播到 token 位置 | `lesson-06-09` | `lesson-06-10` |
| [07](../07_Eight_Hour_Experiment.ipynb) | 1　从配置计算训练预算 | `lesson-07-04` | `lesson-07-05` |
| [07](../07_Eight_Hour_Experiment.ipynb) | 2　把正确题划分为保留、新增和丢失 | `lesson-07-09` | `lesson-07-10` |
