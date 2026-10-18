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
