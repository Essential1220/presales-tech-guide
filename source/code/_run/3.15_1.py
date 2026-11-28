import numpy as np

np.random.seed(0)
# 圆圈数据：离原点近（半径 < 1）是类 1，外圈是类 0——一条直线怎么画都分不开
X = np.random.uniform(-2, 2, size=(400, 2))
y = (np.sqrt((X ** 2).sum(1)) < 1).astype(float)
sig = lambda z: 1 / (1 + np.exp(-z))

def logistic(F, y, steps=3000, lr=0.5):        # 逻辑回归：传统 ML 代表
    F = np.c_[F, np.ones(len(F))]
    w = np.zeros(F.shape[1])
    for _ in range(steps):
        w -= lr * F.T @ (sig(F @ w) - y) / len(y)
    return np.mean((sig(F @ w) > 0.5) == y)

print("全猜圈外的基线:", 1 - y.mean())
# 1) 原始特征 (x1, x2) 直接喂：
print("逻辑回归 + 原始特征:", logistic(X, y))
# 2) 人工设计一个特征 r² = x1² + x2²（这一步需要人"看出"规律是圆）：
print("逻辑回归 + 人工特征 r²:", logistic((X ** 2).sum(1, keepdims=True), y))

# 3) 两层神经网络：只给原始 (x1, x2)，让隐藏层自己学特征
W1, b1 = np.random.randn(2, 16) * 0.5, np.zeros(16)
W2, b2 = np.random.randn(16) * 0.5, 0.0
for _ in range(5000):
    h = np.tanh(X @ W1 + b1)                   # 隐藏层：自动造出的 16 个特征
    p = sig(h @ W2 + b2)
    g = (p - y) / len(y)                       # 交叉熵对输出的梯度
    gh = np.outer(g, W2) * (1 - h ** 2)        # 链式法则回传到隐藏层
    W2 -= 1.0 * h.T @ g;  b2 -= 1.0 * g.sum()
    W1 -= 1.0 * X.T @ gh; b1 -= 1.0 * gh.sum(0)
a = X @ W1 + b1
h = np.tanh(a)
p = sig(h @ W2 + b2)
print("两层网络 + 原始特征:", np.mean((p > 0.5) == y))
