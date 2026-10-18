# -*- coding: utf-8 -*-
"""3.6 正文那组 MNIST 数字复核：学习率四档 + 三种调度 15 轮。"""
import gzip, math, struct, time
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def read_idx(path):
    with gzip.open(path, "rb") as f:
        buf = f.read()
    magic, n, d = struct.unpack(">III", buf[:12]) if buf[2:4] == b"\x08\x03" else (None, None, None)
    if magic is None:
        magic, n = struct.unpack(">II", buf[:8])
        arr = torch.frombuffer(bytearray(buf[8:]), dtype=torch.uint8)
    else:
        h, w = struct.unpack(">II", buf[8:16])
        arr = torch.frombuffer(bytearray(buf[16:]), dtype=torch.uint8).view(n, h * w)
    return arr


Xtr = read_idx("_scratch/mnist/train-images-idx3-ubyte.gz").float().div(255)
ytr = read_idx("_scratch/mnist/train-labels-idx1-ubyte.gz").long()
Xte = read_idx("_scratch/mnist/t10k-images-idx3-ubyte.gz").float().div(255)
yte = read_idx("_scratch/mnist/t10k-labels-idx1-ubyte.gz").long()
train = DataLoader(TensorDataset(Xtr, ytr), batch_size=64, shuffle=False)
test = DataLoader(TensorDataset(Xte, yte), batch_size=1000)


def model():
    torch.manual_seed(0)
    return nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))


def evaluate(m):
    m.eval(); good = tot = 0; loss = 0.0
    with torch.no_grad():
        for x, y in test:
            out = m(x)
            loss += nn.functional.cross_entropy(out, y, reduction="sum").item()
            good += (out.argmax(1) == y).sum().item(); tot += len(y)
    return loss / tot, good / tot


print("=== A 学习率四档：Adam，5 轮 ===")
for lr in (10.0, 1.0, 0.1, 0.00001):
    m = model()
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    first = None
    t0 = time.time()
    for ep in range(5):
        for x, y in train:
            loss = nn.functional.cross_entropy(m(x), y)
            if first is None:
                first = loss.item()
            opt.zero_grad(); loss.backward(); opt.step()
    L, acc = evaluate(m)
    print(f"  lr={lr:<9} 第一步 loss={first:.2f}  5 轮后 loss={L:.3f} 测试准确率={acc:.3%}  ({time.time()-t0:.0f}s)")

print("\n=== B 三种调度：SGD+动量0.9，15 轮 ===")
steps_epoch = len(train)
total = steps_epoch * 15


def run_sched(kind, lr=0.1):
    m = model()
    opt = torch.optim.SGD(m.parameters(), lr=lr, momentum=0.9)
    warm = max(1, int(0.1 * total))

    def lr_at(step):
        if kind == "fixed":
            return lr
        if step < warm:
            return lr * step / warm
        if kind == "onecycle":                       # 峰值 lr 高、末段压到 1e-6 量级
            if step < 0.3 * total:
                return lr / 25 + (lr * 3 - lr / 25) * step / (0.3 * total)
            p = (step - 0.3 * total) / (total - 0.3 * total)
            return 1e-6 + (lr * 3 - 1e-6) * 0.5 * (1 + math.cos(math.pi * p))
        p = (step - warm) / (total - warm)
        return lr * 0.5 * (1 + math.cos(math.pi * p))

    best = 0.0; last = 0.0
    step = 0
    for ep in range(15):
        for x, y in train:
            for grp in opt.param_groups:
                grp["lr"] = lr_at(step)
            loss = nn.functional.cross_entropy(m(x), y)
            opt.zero_grad(); loss.backward(); opt.step()
            step += 1
        _, acc = evaluate(m)
        best = max(best, acc); last = acc
    return last, best


for kind in ("fixed", "warmup+cos", "onecycle"):
    last, best = run_sched(kind)
    print(f"  {kind:12} 15 轮后 {last:.2%}（最高 {best:.2%}）")
