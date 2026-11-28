# -*- coding: utf-8 -*-
"""2.2 手搓 GD 那段代码的「改哪会坏」实测：改学习率、去掉单位换算、去掉噪声、换 seed。"""
import numpy as np
np.seterr(over='ignore', invalid='ignore')


def make(seed=0, noise=15.0, rescale=True):
    np.random.seed(seed)
    area = np.random.uniform(90, 150, 100)
    y = 2.5 * area + 30 + np.random.randn(100) * noise
    x = area / 100 if rescale else area
    return x, y


def gd(x, y, lr, steps=100_000):
    w, b = 0.0, 0.0
    for _ in range(steps):
        err = w * x + b - y
        w -= lr * 2 * (err @ x) / len(x)
        b -= lr * 2 * err.mean()
    return w, b, float(np.mean((w * x + b - y) ** 2))


def line(name, x, y, lr, back):
    w, b, l = gd(x, y, lr)
    wf = w / back
    print(f"{name:<26} lr={lr:<6} w={w:12.3f}  b={b:9.2f}  loss={l:14.2f}  折回㎡={wf:8.3f}")


print("== 基线（正文那组）==")
x0, y0 = make()
line("基线 面积÷100 噪声15", x0, y0, 0.01, 100)

print("\n== 改学习率（数据不动）==")
for lr in (0.001, 0.01, 0.05, 0.11, 0.12, 0.5):
    line("lr 扫描", x0, y0, lr, 100)

print("\n== 去掉单位换算（x 直接用 90~150）==")
x1, y1 = make(rescale=False)
for lr in (0.01, 0.001, 0.0004, 0.005):
    line("不÷100", x1, y1, lr, 1)

print("\n== 去掉噪声 ==")
x2, y2 = make(noise=0.0)
line("噪声 0", x2, y2, 0.01, 100)

print("\n== 换 seed ==")
for s in (1, 7):
    xs, ys = make(seed=s)
    line(f"seed={s}", xs, ys, 0.01, 100)

print("\n== 只跑 1000 轮（欠训练）==")
w, b, l = gd(x0, y0, 0.01, 1000)
print(f"1000 轮: w={w:.2f} b={b:.2f} loss={l:.2f} 折回㎡={w / 100:.3f}")

print("\n== 块二：同一套 gd 换激活，x=8 会发生什么 ==")
X = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
y_reg = np.array([2.1, 3.9, 6.2, 7.8, 10.1])
y_clf = np.array([0.0, 0.0, 0.0, 1.0, 1.0])


def gd2(fit_y, activate, epochs=2000, lr=0.01, loss="mse", activate_grad=None):
    # mse 默认配恒等输出；配 sigmoid 时传 activate_grad=lambda p: p*(1-p)。
    # ce 专指 sigmoid + 二元交叉熵，对 z 的导数已化简为 p-y。
    w, b = 0.0, 0.0
    n = len(X)
    for _ in range(epochs):
        pred = activate(X * w + b)
        delta = pred - fit_y
        if loss == "mse" and activate_grad is not None:
            delta = delta * activate_grad(pred)
        factor = 2 if loss == "mse" else 1
        w -= lr * factor * (delta @ X) / n
        b -= lr * factor * delta.mean()
    return w, b


sig = lambda z: 1 / (1 + np.exp(-z))
lw, lb = gd2(y_reg, lambda z: z)
cw, cb = gd2(y_clf, sig, loss="ce")
print(f"线性回归 w={lw:.3f} b={lb:.3f}: x=8 → {lw * 8 + lb:.2f}   x=1 → {lw + lb:.2f}")
print(f"逻辑回归（交叉熵） w={cw:.3f} b={cb:.3f}: z(8)={cw * 8 + cb:.3f} → σ={sig(cw * 8 + cb):.4f}   "
      f"z(1)={cw + cb:.3f} → σ={sig(cw + cb):.4f}")

# 硬拿线性回归拟合 0/1 标签
rw, rb = gd2(y_clf, lambda z: z)
print(f"线性回归硬拟合 0/1: w={rw:.3f} b={rb:.3f} → x=1 得 {rw + rb:.2f}、x=8 得 {rw * 8 + rb:.2f}")

# sigmoid 端点推力：z=+4 与 z=+0.5 时 σ 的斜率
for z in (0.0, 0.5, 2.0, 4.0):
    s = sig(np.array(z))
    print(f"z={z:>4}: σ={s:.4f}  斜率 σ(1−σ)={float(s * (1 - s)):.4f}")
