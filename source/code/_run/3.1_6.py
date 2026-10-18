import numpy as np

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([0, 1, 1, 0])                     # 异或：两个输入不同才是 1
step = lambda z: (z >= 0).astype(int)          # 感知机的判断：z ≥ 0 输出 1

# 1) 单层感知机：用 3.1 的更新规则练 100 轮
w, b = np.zeros(2), 0.0
for _ in range(100):
    for xi, yi in zip(X, y):
        err = yi - step(xi @ w + b)            # 猜对了 err=0，什么都不改
        w += err * xi
        b += err
print("单层感知机准确率:", np.mean(step(X @ w + b) == y))   # 一条直线最多分对一半

# 2) 两层：第一层两个神经元分别算"或""与"，第二层算"是或、但不是与"
h_or  = step(X @ np.array([1, 1]) - 0.5)       # 至少一个是 1
h_and = step(X @ np.array([1, 1]) - 1.5)       # 两个都是 1
out   = step(h_or - h_and - 0.5)
print("两层网络输出:", out, " 目标:", y)
