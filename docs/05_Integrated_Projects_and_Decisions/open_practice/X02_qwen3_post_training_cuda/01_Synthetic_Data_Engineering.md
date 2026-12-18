# 01 · 从题面生成可核验的训练数据

从真实训练题抽取结构，重采样数值，最后只依据新题面求解。以 Gravity 为例，先比较生成时的参数与题面能够支持的答案，再把相同方法应用到 Equation。

[课程目录](README.md)　·　[数据说明](data/README.md)
## 1　从观测值重新估计重力常数

在 $d_i=\frac12 g t_i^2$ 中只有 $g$ 未知。最小化所有观测的距离残差平方和，对 $g$ 求导并令其为零，得到

$$S=\sum_i t_i^2d_i,\qquad T=\sum_i t_i^4,\qquad \hat g=2S/T.$$

在查询时刻 $q$，预测距离为 $\hat g q^2/2$。题面中的距离已经舍入，某一行反推的常数可能和其他行略有不同。先试着用全部观测量拟合。

```python
import random
from math import fsum, isclose
from utils import solvers, scoring
from utils.course_protocol import csv_rows, TASKSET, read_rows
from utils.course_06b_data import gravity_augmentation, roman_teacher, equation_teacher
from utils.course_06b_v3 import gravity_steps, gravity_check

train = csv_rows("train")
parent = next(r for r in train if r["task_type"] == "gravity")
# 固定随机种子以便复算。拟合只看新题面的观测值，不读取生成器内部的真实 g。
sample = gravity_augmentation(parent, random.Random(17011), vars(solvers))
print(sample["prompt"])
obs, q = solvers._gravity_prompt_parts(sample["prompt"])
```

### 练习 1　拟合全部观测，最后再舍入

手算一个无噪声的例子：观测为 (1, 5)、(2, 20) 时，S = 5 + 80 = 85，T = 1 + 16 = 17，因此 g = 10，3 秒时预测 45。真实观测带舍入误差，比较未舍入的 g 和最终保留两位小数的距离要用不同的标准。

```python
def fit_gravity(obs, query):
    values = [(float(t), float(d)) for t, d in obs]
    # fsum 减小累加误差；这里不能先把每个观测单独反推的 g 舍入后取平均。
    s = fsum(t*t*d for t, d in values)
    total = fsum(t**4 for t, _ in values)
    g = 2*s / total
    return g, g * float(query)**2 / 2
```


```python
g, distance = fit_gravity(obs, q)
# 独立求解器只读题面。先比拟合值，再比最终交付给评分器的字符串。
public = solvers.gravity_nl_public_reference(sample["prompt"])
assert isclose(g, public["g_ols"], rel_tol=1e-10)
assert f"{distance:.2f}" == sample["answer"]
assert fit_gravity([(1, 5), (2, 20)], 3) == (10, 45)
print("拟合值", g, "预测距离", f"{distance:.2f}")
```

## 2　同一道题生成两种解法

详解展开每个乘法，简解用一行表格记录两个贡献值和两个累计值。二者共享原题和末答。先让求解器生成，再让另一条计算路径从公开题面逐行核对。第 04 章会用这两种写法构造偏好对。

```python
reference = solvers.gravity_c2_solver_reference(sample["prompt"])
for compact in (False, True):
    steps = gravity_steps(reference, compact)
    assert gravity_check(steps, public)[0] == "verified"
    print(steps, "\n")
# 故意破坏一行中间计算，保留原末答。核验器仍应拒绝它。
assert gravity_check(steps.replace(steps.splitlines()[1], "0 0 | 0 0"), public)[0] != "verified"
```

## 3　另外两类题怎样核验

Roman 采用标准写法，可以将数字拆成百位、十位、个位，分别转换后拼接。Equation 的同一符号在一道题内必须遵守同一规则。枚举满足全部公开样例和全局约束的赋值，再收集它们给出的查询结果。多个规则可能给出同一个末答。

```python
roman = next(r for r in train if r["task_type"] == "numeral_system")
print(roman_teacher(roman, vars(solvers), vars(scoring))["completion"])
eq = read_rows(TASKSET / "online.jsonl")[0]
print(eq["prompt"])
# 只传公开题面，保留所有可行规则给出的输出，再判断是否唯一。
audit = solvers.audit_equation_agreement(eq["prompt"])
print("可行输出", audit["verifier"]["query_outputs"])
```

### 练习 2　区分唯一末答和唯一规则

两条规则都给出 `03` 时，规则不唯一，但我们可以确定答案。若另一条规则给出 `3`，即使数值相同，也无法确定输出字符串。空候选集表示没有证据，同样应返回假。

```python
def unique_output(outputs, expected):
    # 用单元素集合做等值判断，同时要求存在解、没有其他输出、且答案与预期相同。
    return set(outputs) == {expected}
```


```python
# 依次测试：多条规则同解、前导零有歧义、没有规则；最后才检查真实题目。
assert unique_output(["03", "03"], "03")
assert not unique_output(["03", "3"], "03")
assert not unique_output([], "03")
assert audit["passed"] and unique_output(audit["verifier"]["query_outputs"], eq["answer"])
print(equation_teacher(eq, vars(solvers), contrast=True)["completion"])
```

上面的在线训练题仅用于演示如何核验。样例代码不会把它写入 SFT 数据。实际数据使用独立的题目集合，合成样本保留来源题号，便于检查重复与泄漏。
## 回顾

优质的合成数据至少能回答三个问题。新题来自哪里？仅凭题面能否确定答案？每一步计算能否独立复核？

[上一章 · 建立可信的基线](00_Baseline_Diagnosis.md)　·　[下一章 · 逐步改写提示词](02_Prompt_Engineering.md)
