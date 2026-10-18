import torch
from torch import nn
g = torch.Generator().manual_seed(0)
centers = torch.randn(10, 64, generator=g)          # 10 个类，每类一个中心点
y = torch.randint(0, 10, (2000,), generator=g)
X = centers[y] + 1.5 * torch.randn(2000, 64, generator=g)   # 每个样本 = 中心 + 噪声
Xtr, ytr, Xte, yte = X[:1600], y[:1600], X[1600:], y[1600:]

def run(lr, warmup):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warmup))
    losses = []
    for step in range(300):
        idx = torch.randint(0, len(Xtr), (32,))
        loss = nn.functional.cross_entropy(model(Xtr[idx]), ytr[idx])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        losses.append(loss.item())
    acc = (model(Xte).argmax(1) == yte).float().mean().item()
    return max(losses[:50]), acc

for lr in (0.05, 0.1):
    for w in (1, 100):
        top, acc = run(lr, w)
        print(f"lr={lr} warmup={w:3d}步  前50步最大loss={top:.2f}  测试准确率={acc:.4f}")
