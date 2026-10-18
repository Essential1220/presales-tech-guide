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
