# 第零部分：Python、PyTorch 与实验基础

## Part 概览

模型代码中的形状错误、梯度中断、状态遗漏和计时偏差，往往来自基础接口没有对齐。Part 00 从数据与函数开始，逐步学习张量、模型对象、训练更新和模型组件，并用小规模 CPU 示例检查结果。

## 学习路线

0A 讲 Python 与 NumPy，0B–0D 把这些操作用到张量、梯度、训练循环和 Transformer 组件。熟悉 Python 与 NumPy 的读者可以直接使用 0B。0E 提供独立的调试和测量练习。需要处理并发任务时，可以从 0A 进入 0F 的标准库 CPU 分支。

![Part 00 学习路线与诊断入口](../docs/public/00_Prerequisites/part00_learning_route.svg)

## 学习组入口

| 学习组 | 能解释什么 |
|:---|:---|
| [0A Python、NumPy 与工程入口](./0A.md) | 函数、数组和配置怎样组织输入与运行路径。 |
| [0B PyTorch 张量与自动求导](./0B.md) | 张量怎样改变形状、共享存储和计算梯度。 |
| [0C 模型与训练生命周期](./0C.md) | 模型状态怎样注册、保存和恢复，参数在什么时候更新。 |
| [0D Transformer Block 与模型组件](./0D.md) | 注意力、激活和归一化怎样改变隐状态。 |
| [0E 运行诊断与实验基础](./0E.md) | 怎样定位首个失败点，测量时间与显存并比较实验结果。 |
| [0F 并发、进程与任务协作（按需）](./0F.md) | 怎样启动任务、区分共享状态、收集结果，并处理超时、取消和资源清理。 |

## 后续衔接

模型组件在 [Part 02](../02_PyTorch_Algorithms/2_1.md) 组装为解码器块，其变体见[模型架构演进](../topic_discussion/llm_architecture_evolution/intro.md)。梯度与更新见[反向传播与训练机制](../topic_discussion/backpropagation_training_mechanism/intro.md)。设备资源和执行条件由 [Part 01](../01_Hardware_Math_and_Systems/intro.md) 展开，具体测量方法见[性能优化](../topic_discussion/performance_optimization/methods/intro.md)。

## 环境说明

使用 [`BASE-CPU`](../docs/guide.md#base-cpu) 运行本部分的参考代码与验证。后续 GPU、编译工具链或多卡实验，按目标页面的环境说明准备。

0F 只使用 Python 3.10 及以上的标准库，可以直接使用现有 Python 解释器运行。
