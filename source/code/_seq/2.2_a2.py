w, b, lr = 0.0, 0.0, 0.01
print(f"起步      w=   0.00  b=   0.00  loss={np.mean(y**2):9.2f}")
for t in range(100_001):
    err = w * x + b - y                 # 每个样本的"预测减真实"
    w -= lr * 2 * (err @ x) / len(x)    # (1/n)·∑2(ŷ−y)x
    b -= lr * 2 * err.mean()            # (1/n)·∑2(ŷ−y)，b 不带 x
    if t in (0, 10_000, 20_000, 100_000):
        loss = np.mean((w * x + b - y) ** 2)
        print(f"第{t:>6}轮  w={w:7.2f}  b={b:6.2f}  loss={loss:9.2f}")
