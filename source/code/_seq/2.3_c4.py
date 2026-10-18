np.random.seed(0)
area = np.random.uniform(90, 150, 100)   # 特征一：面积，单位平米（大数）
age  = np.random.uniform(1, 30, 100)     # 特征二：房龄，单位年（小数）
y = 2.5 * area - 8.0 * age + 50 + np.random.randn(100) * 15   # 真实规律 + 噪声

def loss(W):
    return float(np.mean((area * W[0] + age * W[1] + W[2] - y) ** 2))

def grad(W):
    err = area * W[0] + age * W[1] + W[2] - y
    return np.array([2 * (err @ area) / 100, 2 * (err @ age) / 100, 2 * err.mean()])


for lr in [5e-5, 8e-5]:
    W = np.zeros(3)
    for _ in range(50):
        W = W - lr * grad(W)
    L = loss(W)
    print(f"GD     lr={lr:g}   50 步后 loss = {L:.3g}", "（稳定）" if L < 1e6 else "（发散！）")


def run(opt, lr, max_steps=200000):
    W = np.zeros(3); v = np.zeros(3); s = np.zeros(3)
    b1, b2, eps = 0.9, 0.999, 1e-8
    for t in range(1, max_steps + 1):
        g = grad(W)
        if   opt == 'GD':       W = W - lr * g
        elif opt == 'Momentum': v = 0.9 * v - lr * g; W = W + v
        elif opt == 'AdaGrad':  s = s + g * g;         W = W - lr * g / (np.sqrt(s) + eps)
        elif opt == 'RMSProp':  s = 0.9 * s + 0.1 * g * g; W = W - lr * g / (np.sqrt(s) + eps)
        elif opt == 'Adam':
            v = b1 * v + (1 - b1) * g
            s = b2 * s + (1 - b2) * g * g
            W = W - lr * (v / (1 - b1 ** t)) / (np.sqrt(s / (1 - b2 ** t)) + eps)
        if loss(W) <= 200:
            return f"第 {t} 步到位"
    return f"{max_steps} 步仍未到位（loss = {loss(W):.0f}，越走越慢）"

for opt, lr in [('GD', 5e-5), ('Momentum', 8e-6), ('AdaGrad', 2.0), ('RMSProp', 0.002), ('Adam', 0.1)]:
    print(f"{opt:<9} lr={lr:<8g} {run(opt, lr)}")


import numpy as np

np.random.seed(0)
area = np.random.uniform(90, 150, 100)   # 特征一：面积，单位平米（大数）
age  = np.random.uniform(1, 30, 100)     # 特征二：房龄，单位年（小数）
y = 2.5 * area - 8.0 * age + 50 + np.random.randn(100) * 15   # 真实规律 + 噪声

def loss(W):
    return float(np.mean((area * W[0] + age * W[1] + W[2] - y) ** 2))

def grad(W):
    err = area * W[0] + age * W[1] + W[2] - y
    return np.array([2 * (err @ area) / 100, 2 * (err @ age) / 100, 2 * err.mean()])

# 先探路：朴素 GD 的学习率上限在哪
for lr in [5e-5, 8e-5]:
    W = np.zeros(3)
    for _ in range(50):
        W = W - lr * grad(W)
    L = loss(W)
    print(f"GD     lr={lr:g}   50 步后 loss = {L:.3g}", "（稳定）" if L < 1e6 else "（发散！）")

# 五个优化器同一条起跑线：W 从 (0,0,0) 出发，loss 压到 200（最优解约 187）算到位
def run(opt, lr, max_steps=200000):
    W = np.zeros(3); v = np.zeros(3); s = np.zeros(3)
    b1, b2, eps = 0.9, 0.999, 1e-8
    for t in range(1, max_steps + 1):
        g = grad(W)
        if   opt == 'GD':       W = W - lr * g
        elif opt == 'Momentum': v = 0.9 * v - lr * g; W = W + v
        elif opt == 'AdaGrad':  s = s + g * g;         W = W - lr * g / (np.sqrt(s) + eps)
        elif opt == 'RMSProp':  s = 0.9 * s + 0.1 * g * g; W = W - lr * g / (np.sqrt(s) + eps)
        elif opt == 'Adam':
            v = b1 * v + (1 - b1) * g
            s = b2 * s + (1 - b2) * g * g
            W = W - lr * (v / (1 - b1 ** t)) / (np.sqrt(s / (1 - b2 ** t)) + eps)
        if loss(W) <= 200:
            return f"第 {t} 步到位"
    return f"{max_steps} 步仍未到位（loss = {loss(W):.0f}，越走越慢）"

for opt, lr in [('GD', 5e-5), ('Momentum', 8e-6), ('AdaGrad', 2.0), ('RMSProp', 0.002), ('Adam', 0.1)]:
    print(f"{opt:<9} lr={lr:<8g} {run(opt, lr)}")
