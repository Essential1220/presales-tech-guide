import numpy as np

X = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
y_reg = np.array([2.1, 3.9, 6.2, 7.8, 10.1])        # 回归目标：房价
y_clf = np.array([0, 0, 0, 1, 1])                    # 分类目标：买/不买

def gd(fit_y, activate, epochs=2000, lr=0.01, loss="mse", activate_grad=None):
    # mse 默认配恒等输出；配 sigmoid 时传 activate_grad=lambda p: p*(1-p)。
    # ce 专指 sigmoid + 二元交叉熵，对 z 的导数已化简为 p-y。
    w, b = 0.0, 0.0
    n = len(X)
    for _ in range(epochs):
        z = X.ravel() * w + b
        pred = activate(z)
        delta = pred - fit_y
        if loss == "mse" and activate_grad is not None:
            delta = delta * activate_grad(pred)
        factor = 2 if loss == "mse" else 1
        w -= lr * factor * (delta @ X.ravel()) / n
        b -= lr * factor * delta.mean()
    return w, b

lin_w, lin_b = gd(y_reg, lambda z: z)                # 线性回归：不加激活
sig = lambda z: 1 / (1 + np.exp(-z))                 # sigmoid：压到 0~1
log_w, log_b = gd(y_clf.astype(float), sig, loss="ce")

print(f"线性回归: y = {lin_w:.3f}x + {lin_b:.3f}  → 预测 x=6 → {lin_w*6+lin_b:.2f}")
print(f"逻辑回归（交叉熵）: w={log_w:.3f} b={log_b:.3f} → P(买|x=6) = {sig(log_w*6+log_b):.3f}")
