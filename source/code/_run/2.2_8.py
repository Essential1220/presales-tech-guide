import numpy as np

X = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
y_reg = np.array([2.1, 3.9, 6.2, 7.8, 10.1])        # 回归目标：房价
y_clf = np.array([0, 0, 0, 1, 1])                    # 分类目标：买/不买

def gd(fit_y, activate, epochs=2000, lr=0.01):
    w, b = 0.0, 0.0
    n = len(X)
    for _ in range(epochs):
        pred = activate(X.ravel() * w + b)           # 前向：wx+b，再过激活
        err = pred - fit_y
        w -= lr * (err @ X.ravel()) / n              # 梯度下降更新 w
        b -= lr * err.mean()                         # 更新 b
    return w, b

lin_w, lin_b = gd(y_reg, lambda z: z)                # 线性回归：不加激活
sig = lambda z: 1 / (1 + np.exp(-z))                 # sigmoid：压到 0~1
log_w, log_b = gd(y_clf.astype(float), sig)

print(f"线性回归: y = {lin_w:.2f}x + {lin_b:.2f}  → 预测 x=6 → {lin_w*6+lin_b:.1f}")
print(f"逻辑回归: P(买|x=6) = {sig(log_w*6+log_b):.2f}  → 大于 0.5 判为买")
# 一套梯度下降，输出层换激活函数，就从"预测数值"变成了"预测概率"
