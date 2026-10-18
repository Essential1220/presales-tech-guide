np.random.seed(0)                       # 定死随机数，读者跑出来和本文一模一样
area = np.random.uniform(90, 150, 100)
y = 2.5 * area + 30 + np.random.randn(100) * 15
x = area / 100                          # 换算成百平米，缩小 w、b 的量纲差异


w, b, lr = 0.0, 0.0, 0.01
print(f"起步      w=   0.00  b=   0.00  loss={np.mean(y**2):9.2f}")
for t in range(100_001):
    err = w * x + b - y                 # 每个样本的"预测减真实"
    w -= lr * 2 * (err @ x) / len(x)    # (1/n)·∑2(ŷ−y)x
    b -= lr * 2 * err.mean()            # (1/n)·∑2(ŷ−y)，b 不带 x
    if t in (0, 10_000, 20_000, 100_000):
        loss = np.mean((w * x + b - y) ** 2)
        print(f"第{t:>6}轮  w={w:7.2f}  b={b:6.2f}  loss={loss:9.2f}")


def train_adam(steps, lr):
    w, b = 0.0, 0.0
    mw = mb = vw = vb = 0.0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for t in range(1, steps + 1):
        err = w * x + b - y
        gw, gb = 2 * (err @ x) / len(x), 2 * err.mean()
        mw = beta1 * mw + (1 - beta1) * gw          # 一阶矩：方向
        vw = beta2 * vw + (1 - beta2) * gw ** 2     # 二阶矩：大小
        w -= lr * (mw / (1 - beta1 ** t)) / (np.sqrt(vw / (1 - beta2 ** t)) + eps)
        b -= lr * (mb / (1 - beta1 ** t)) / (np.sqrt(vb / (1 - beta2 ** t)) + eps)
    return w, b, np.mean((w * x + b - y) ** 2)

for name, fn in (("标准 GD", train_gd), ("Adam", train_adam)):
    w2, b2, l2 = fn(20_000, 0.5)                    # 同一个大学习率 0.5
    print(f"{name} lr=0.5 跑 2 万轮: w={w2:8.2f}  b={b2:7.2f}  loss={l2:11.2f}")


import numpy as np
np.seterr(over='ignore', invalid='ignore')   # 标准 GD 发散时会数值溢出，先让 numpy 闭嘴

# 100 套房：面积 90~150 ㎡，真实规律 房价 = 2.5×面积 + 30（万），再加噪声
np.random.seed(0)
area = np.random.uniform(90, 150, 100)
y = 2.5 * area + 30 + np.random.randn(100) * 15
x = area / 100                          # 换算成百平米，缩小 w、b 的量纲差异

# 手搓梯度下降：MSE 对 w、b 求偏导，链式法则展开就是 2(ŷ−y)x 和 2(ŷ−y)
w, b, lr = 0.0, 0.0, 0.01
print(f"起步      w=   0.00  b=   0.00  loss={np.mean(y**2):9.2f}")
for t in range(100_001):
    err = w * x + b - y
    w -= lr * 2 * (err @ x) / len(x)
    b -= lr * 2 * err.mean()
    if t in (0, 10_000, 20_000, 100_000):
        loss = np.mean((w * x + b - y) ** 2)
        print(f"第{t:>6}轮  w={w:7.2f}  b={b:6.2f}  loss={loss:9.2f}")
print(f"手搓 GD 最终: 房价 = {w/100:.3f}×面积(㎡) + {b:.2f}  （真值 2.5×面积 + 30）")

# 手搓 Adam：一阶矩管方向（动量），二阶矩管步幅（自适应），时间步从 1 开始做偏差校正
def train_adam(steps, lr):
    w, b = 0.0, 0.0
    mw = mb = vw = vb = 0.0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for t in range(1, steps + 1):
        err = w * x + b - y
        gw, gb = 2 * (err @ x) / len(x), 2 * err.mean()
        mw = beta1 * mw + (1 - beta1) * gw
        mb = beta1 * mb + (1 - beta1) * gb
        vw = beta2 * vw + (1 - beta2) * gw ** 2
        vb = beta2 * vb + (1 - beta2) * gb ** 2
        w -= lr * (mw / (1 - beta1 ** t)) / (np.sqrt(vw / (1 - beta2 ** t)) + eps)
        b -= lr * (mb / (1 - beta1 ** t)) / (np.sqrt(vb / (1 - beta2 ** t)) + eps)
    return w, b, np.mean((w * x + b - y) ** 2)

def train_gd(steps, lr):
    w, b = 0.0, 0.0
    for _ in range(steps):
        err = w * x + b - y
        w -= lr * 2 * (err @ x) / len(x)
        b -= lr * 2 * err.mean()
    return w, b, np.mean((w * x + b - y) ** 2)

# 同一个学习率 0.5：标准 GD 直接发散，Adam 稳稳收敛
for name, fn in (("标准 GD", train_gd), ("Adam", train_adam)):
    w2, b2, l2 = fn(20_000, 0.5)
    print(f"{name} lr=0.5 跑 2 万轮: w={w2:8.2f}  b={b2:7.2f}  loss={l2:11.2f}")


X = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
y_reg = np.array([2.1, 3.9, 6.2, 7.8, 10.1])        # 回归目标：房价
y_clf = np.array([0, 0, 0, 1, 1])                    # 分类目标：买/不买


def gd(fit_y, activate, epochs=2000, lr=0.01):
    w, b = 0.0, 0.0
    n = len(X)
    for _ in range(epochs):
        pred = activate(X.ravel() * w + b)           # 前向：wx+b，再过激活
        err = pred - fit_y                           # 预测减真实
        w -= lr * (err @ X.ravel()) / n              # 梯度下降更新 w
        b -= lr * err.mean()                         # 更新 b
    return w, b


lin_w, lin_b = gd(y_reg, lambda z: z)                # 线性回归：不加激活
sig = lambda z: 1 / (1 + np.exp(-z))                 # sigmoid：压到 0~1
log_w, log_b = gd(y_clf.astype(float), sig)          # .astype(float)：整数标签会截断小数

print(f"线性回归: y = {lin_w:.2f}x + {lin_b:.2f}  → 预测 x=6 → {lin_w*6+lin_b:.1f}")
print(f"逻辑回归: P(买|x=6) = {sig(log_w*6+log_b):.2f}  → 大于 0.5 判为买")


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
