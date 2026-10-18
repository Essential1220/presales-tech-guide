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
