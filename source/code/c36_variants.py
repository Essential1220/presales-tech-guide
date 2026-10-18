# -*- coding: utf-8 -*-
"""3.6 复核：正文那张学习率七档表 + 线性缩放 + 抖动/临界/调度四组变体。
口径：MLP 784→128→10、MNIST 全量训练集、Adam、batch 64、不打乱、无增强、seed 0、CPU。
"""
import gzip, struct, math, time
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def read_idx(path):
    with gzip.open(path, "rb") as f:
        buf = f.read()
    if buf[2:4] == b"\x08\x03":
        magic, n, d = struct.unpack(">III", buf[:12])
        h, w = struct.unpack(">II", buf[8:16])
        return torch.frombuffer(bytearray(buf[16:]), dtype=torch.uint8).view(n, h * w)
    magic, n = struct.unpack(">II", buf[:8])
    return torch.frombuffer(bytearray(buf[8:]), dtype=torch.uint8)


Xtr = read_idx("_scratch/mnist/train-images-idx3-ubyte.gz").float().div(255)
ytr = read_idx("_scratch/mnist/train-labels-idx1-ubyte.gz").long()
Xte = read_idx("_scratch/mnist/t10k-images-idx3-ubyte.gz").float().div(255)
yte = read_idx("_scratch/mnist/t10k-labels-idx1-ubyte.gz").long()


def model():
    torch.manual_seed(0)
    return nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))


def evaluate(m):
    m.eval()
    good = tot = 0
    with torch.no_grad():
        for x, y in zip(Xte.split(1000), yte.split(1000)):
            out = m(x)
            good += (out.argmax(1) == y).sum().item(); tot += len(y)
    return good / tot


def run(lr, B=64, epochs=5, warmup=None, record_first_after=False):
    train = DataLoader(TensorDataset(Xtr, ytr), batch_size=B, shuffle=False)
    m = model()
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    sched = None
    if warmup:
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warmup))
    first_before = first_after = None
    peak = 0.0
    for ep in range(epochs):
        for x, y in train:
            loss = nn.functional.cross_entropy(m(x), y)
            if first_before is None:
                first_before = loss.item()
            opt.zero_grad(); loss.backward(); opt.step()
            if sched:
                sched.step()
            if first_after is None:
                first_after = nn.functional.cross_entropy(m(x), y).item()
            peak = max(peak, loss.item())
    return first_before, first_after, peak, evaluate(m)


print("=== A 学习率七档（Adam, B=64, 5 轮）===")
for lr in (10.0, 1.0, 0.1, 0.01, 0.003, 0.001, 0.00001):
    t0 = time.time()
    fb, fa, pk, acc = run(lr)
    print(f"  lr={lr:<9g} 更新前 loss={fb:.2f} 第一步更新后 loss={fa:,.2f} 5 轮后测试准确率={acc:.1%}  ({time.time()-t0:.0f}s)")

print("\n=== B 线性缩放：batch 与 lr 同步翻倍（Adam, 3 轮）===")
for B, lr in ((32, 0.005), (64, 0.01), (128, 0.02), (256, 0.04)):
    t0 = time.time()
    _, _, _, acc = run(lr, B=B, epochs=3)
    print(f"  B={B:<4} lr={lr:<6g} 3 轮后 {acc:.2%}  ({time.time()-t0:.0f}s)")
for B, lr in ((32, 0.01), (128, 0.01)):
    t0 = time.time()
    _, _, _, acc = run(lr, B=B, epochs=3)
    print(f"  对照 B={B:<4} lr={lr:<6g}（不缩放）3 轮后 {acc:.2%}  ({time.time()-t0:.0f}s)")

print("\n=== C 批梯度的抖动：求平均 vs 忘求平均 ===")
np.random.seed(0)
per_sample = np.random.randn(100_000) + 1.0
for B in (4, 16, 64, 256):
    est = [per_sample[np.random.randint(0, len(per_sample), B)].mean() for _ in range(2000)]
    est_sum = [per_sample[np.random.randint(0, len(per_sample), B)].sum() for _ in range(2000)]
    print(f"  B={B:3d}  平均后的抖动={np.std(est):.3f}   忘求平均(直接求和)的抖动={np.std(est_sum):.3f}")

print("\n=== D 学习率临界与「梯度算错」 ===")
for lr in (0.1, 0.5, 0.9, 1.0, 1.1):
    w, path = 1.0, []
    for _ in range(5):
        w = w - lr * 2 * w
        path.append(round(w, 3))
    print(f"  正确梯度 2w：lr={lr}: {path}")
for lr in (0.9, 1.1, 1.9, 2.1):
    w, path = 1.0, []
    for _ in range(5):
        w = w - lr * w                       # 把梯度 2w 写成 w
        path.append(round(w, 3))
    print(f"  错写成 w  ：lr={lr}: {path}")

print("\n=== E warmup：漏掉 sched.step() 会怎样（造数 10 类、64 维、seed 固定）===")
g = torch.Generator().manual_seed(0)
centers = torch.randn(10, 64, generator=g)
y = torch.randint(0, 10, (2000,), generator=g)
X = centers[y] + 1.5 * torch.randn(2000, 64, generator=g)
Xtr2, ytr2, Xte2, yte2 = X[:1600], y[:1600], X[1600:], y[1600:]


def toy(lr, warmup, call_sched=True):
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10))
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warmup))
    losses = []
    for step in range(300):
        i = torch.randint(0, len(Xtr2), (32,))
        loss = nn.functional.cross_entropy(m(Xtr2[i]), ytr2[i])
        opt.zero_grad(); loss.backward(); opt.step()
        if call_sched:
            sched.step()
        losses.append(loss.item())
    acc = (m(Xte2).argmax(1) == yte2).float().mean().item()
    return max(losses[:50]), acc


for lr in (0.05, 0.1):
    for wu, call, tag in ((1, True, 'warmup=1步'), (100, True, 'warmup=100步'), (100, False, '定义了 warmup 但漏 sched.step()')):
        top, acc = toy(lr, wu, call)
        print(f"  lr={lr} {tag:28} 前50步最大loss={top:.2f}  测试准确率={acc:.4f}")
