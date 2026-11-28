# -*- coding: utf-8 -*-
"""2.3 核实：① Adam 不做偏差校正时第一步是变大还是变小；② AdaGrad 与 RMSProp 的步幅账本；
③ 同场赛跑的「改哪会坏」（标准化、Momentum 的 lr、AdaGrad 接近最小二乘解）。"""
import numpy as np

np.set_printoptions(suppress=True)

print("=" * 60)
print("① 偏差校正：第一步到底被压小还是放大")
print("=" * 60)
b1, b2, lr = 0.9, 0.999, 0.1
for g in (10.0, 0.1, 1.0):
    m = (1 - b1) * g
    v = (1 - b2) * g * g
    raw = lr * m / (np.sqrt(v) + 1e-8)
    cor = lr * (m / (1 - b1)) / (np.sqrt(v / (1 - b2)) + 1e-8)
    print(f"g={g:>6}: m={m:<8.4f} v={v:<10.6f} 未校正步幅={raw:>8.4f}  校正后={cor:.4f}  比值={raw / cor:.4f}")
print(f"理论比值 (1-β1)/sqrt(1-β2) = {(1 - b1) / np.sqrt(1 - b2):.4f}")
print(f"到第 10 步 m/(1-β1^10) 的修正系数={1 - b1 ** 10:.4f}, v 的={1 - b2 ** 10:.4f}")
for t in (1, 2, 5, 10, 50, 100, 200, 500, 1150):
    print(f"  t={t:>5}: 1-β1^t={1 - b1 ** t:.5f}  1-β2^t={1 - b2 ** t:.5f}  "
          f"合成放大={(1 - b1 ** t) / np.sqrt(1 - b2 ** t):.4f}")

print()
print("=" * 60)
print("② AdaGrad 只增不减 vs RMSProp 遗忘：g 恒为 2，前 8 步各自的步幅")
print("=" * 60)
sa = 0.0
sr = 0.0
for i in range(1, 9):
    g = 2.0
    sa += g * g
    sr = 0.9 * sr + 0.1 * g * g
    print(f"第{i}步  AdaGrad s={sa:>6.1f} √s={np.sqrt(sa):.3f} 步幅={1.0 * g / np.sqrt(sa):.4f}   "
          f"RMSProp s={sr:>6.3f} √s={np.sqrt(sr):.3f} 步幅={1.0 * g / np.sqrt(sr):.4f}")
sa = 0.0
sr = 0.0
for i in range(1, 100001):
    g = 2.0
    sa += g * g
    sr = 0.9 * sr + 0.1 * g * g
    if i in (1000, 10000, 100000):
        print(f"第{i}步 AdaGrad 步幅={2 / np.sqrt(sa):.6f}  RMSProp 步幅={2 / np.sqrt(sr):.6f}")

print()
print("=" * 60)
print("③ 同场赛跑的改哪会坏")
print("=" * 60)
np.random.seed(0)
area = np.random.uniform(90, 150, 100)
age = np.random.uniform(1, 30, 100)
y = 2.5 * area - 8.0 * age + 50 + np.random.randn(100) * 15


def make(fx):
    a, b = fx

    def loss(W):
        return float(np.mean((a * W[0] + b * W[1] + W[2] - y) ** 2))

    def grad(W):
        err = a * W[0] + b * W[1] + W[2] - y
        return np.array([2 * (err @ a) / 100, 2 * (err @ b) / 100, 2 * err.mean()])
    return loss, grad


def run(loss, grad, opt, lr, target=200, max_steps=200000):
    W = np.zeros(3)
    v = np.zeros(3)
    s = np.zeros(3)
    b1, b2, eps = 0.9, 0.999, 1e-8
    for t in range(1, max_steps + 1):
        g = grad(W)
        if opt == 'GD':
            W = W - lr * g
        elif opt == 'Momentum':
            v = 0.9 * v - lr * g
            W = W + v
        elif opt == 'AdaGrad':
            s = s + g * g
            W = W - lr * g / (np.sqrt(s) + eps)
        elif opt == 'RMSProp':
            s = 0.9 * s + 0.1 * g * g
            W = W - lr * g / (np.sqrt(s) + eps)
        elif opt == 'Adam':
            v = b1 * v + (1 - b1) * g
            s = b2 * s + (1 - b2) * g * g
            W = W - lr * (v / (1 - b1 ** t)) / (np.sqrt(s / (1 - b2 ** t)) + eps)
        with np.errstate(over="ignore", invalid="ignore"):
            L = loss(W)
        if not np.isfinite(L):
            return f"第 {t} 步发散（loss 变 nan）", W, L
        if L <= target:
            return f"第 {t} 步到位", W, L
    return f"{max_steps} 步仍未到位（loss = {L:.0f}）", W, L


raw = make((area, age))
mu = np.array([area.mean(), age.mean(), 0.0])
sd = np.array([area.std(), age.std(), 1.0])
z = (np.array([area, age]) - mu[:2, None]) / sd[:2, None]
std = make((z[0], z[1]))

print("-- 原始量纲（正文那组）--")
for opt, lr in [('GD', 5e-5), ('GD', 6e-5), ('GD', 8e-5), ('Momentum', 8e-6),
                ('Momentum', 5e-5), ('Momentum', 2e-5), ('AdaGrad', 2.0),
                ('RMSProp', 0.002), ('Adam', 0.1), ('Adam', 0.01), ('Adam', 0.5)]:
    r, W, L = run(*raw, opt, lr, max_steps=50000)
    print(f"{opt:<9} lr={lr:<8g} {r:<32} W={np.round(W, 4)}")

print("\n-- 标准化之后（面积、房龄各自减均值除标准差）--")
for opt, lr in [('GD', 0.1), ('GD', 0.01), ('GD', 0.5), ('Momentum', 0.01),
                ('AdaGrad', 0.1), ('Adam', 0.1)]:
    r, W, L = run(*std, opt, lr, max_steps=50000)
    print(f"{opt:<9} lr={lr:<8g} {r:<32} W={np.round(W, 4)}")

print("\n-- AdaGrad 长跑：接近最小二乘解，不是缺陷（原始量纲，lr=2）--")
for ms in (5616, 20000, 100000, 500000):
    r, W, L = run(*raw, 'AdaGrad', 2.0, target=-1, max_steps=ms)
    print(f"跑 {ms:>7} 步：loss={L:.2f}  W={np.round(W, 4)}")

print("\n-- 理论最优 loss（最小二乘闭式解）--")
A = np.column_stack([area, age, np.ones(100)])
wls = np.linalg.lstsq(A, y, rcond=None)[0]
print("闭式解 W =", np.round(wls, 4), " loss =",
      round(float(np.mean((A @ wls - y) ** 2)), 2))
print("目标线 200 vs 最优 loss 的差距：见上")
