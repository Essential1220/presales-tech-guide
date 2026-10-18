import math
import numpy as np

# 学习率：在 L = w² 上做梯度下降，梯度是 2w，每步 w ← w − lr·2w
for lr in (0.1, 0.5, 0.9, 1.1):
    w, path = 1.0, []
    for _ in range(5):
        w = w - lr * 2 * w
        path.append(round(w, 3))
    print(f"lr={lr}: {path}")

# 批大小：真实梯度是 1.0，每条样本的梯度带噪声，看 B 条平均后抖多少
np.random.seed(0)
per_sample = np.random.randn(100_000) + 1.0
for B in (4, 16, 64, 256):
    est = [per_sample[np.random.randint(0, len(per_sample), B)].mean() for _ in range(2000)]
    print(f"B={B:3d}  批梯度的抖动(标准差)={np.std(est):.3f}")

# 轮数：5 万条数据、批大小 64、训练 10 轮
N, B, E = 50_000, 64, 10
steps = math.ceil(N / B)
print("每轮步数:", steps, " 总步数:", steps * E)
