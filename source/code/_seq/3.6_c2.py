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


import torch
import torch.nn as nn
import torch.optim as optim

model = nn.Linear(28 * 28, 10)                 # 简化示例：一个小分类头
opt = optim.Adam(model.parameters(), lr=0.02)  # 基础学习率偏大

# ★ warmup：前 200 步把学习率从 0 线性爬到 0.02，防止开局震荡
warmup_steps = 200
sched = optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1.0, (s + 1) / warmup_steps))

for step in range(500):
    x = torch.randn(64, 28 * 28)               # 假数据
    y = torch.randint(0, 10, (64,))
    opt.zero_grad()
    loss = nn.CrossEntropyLoss()(model(x), y)
    loss.backward()
    opt.step()
    sched.step()                               # 每步更新学习率
    if step in (0, 100, 200, 400):
        lr_now = opt.param_groups[0]["lr"]
        print(f"step={step:3d}  lr={lr_now:.4f}  loss={loss.item():.3f}")
# 不加 warmup 直接 lr=0.02：前 100 步 loss 往往剧烈震荡甚至变 NaN
# 三个旋钮的关系：batch size 翻倍，学习率通常也可以跟着放大
