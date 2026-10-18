import numpy as np
# 玩具"模型"：见过的名人→职业直接记住；没见过的人名只能退回"职业先验"
observed = {"爱因斯坦": "物理学家", "牛顿": "物理学家", "屠呦呦": "药学家", "钱学森": "物理学家"}
prior = {"工程师": 0.40, "教师": 0.30, "医生": 0.20, "律师": 0.10}

def answer(name, T=1.0):
    if name in observed:
        return {observed[name]: 1.0}
    p = np.array(list(prior.values())) ** (1 / T)   # 温度只改分布形状
    p = p / p.sum()
    return {k: round(float(v), 3) for k, v in zip(prior, p)}

print("见过的:  爱因斯坦 ->", answer("爱因斯坦"))
print("没见过:  张三 (T=1.0) ->", answer("张三", 1.0))
print("没见过:  张三 (T=0.3) ->", answer("张三", 0.3))
print("没见过:  李四 (T=0.3) ->", answer("李四", 0.3))

# 自一致性投票的手算：5 次采样取多数票
from math import comb
def majority5(p):
    return sum(comb(5, k) * p**k * (1-p)**(5-k) for k in range(3, 6))
for p in (0.6, 0.4):
    print(f"单次正确率 {p} → 5 次多数票正确率 {majority5(p):.3f}")
