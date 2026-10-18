# -*- coding: utf-8 -*-
"""3.3 实测：小网络训练轨迹 + 改哪会坏"""
import numpy as np
import torch
import torch.nn as nn

print("=== A 正文的 3 层小网络，100 轮全轨迹 ===")
x = torch.tensor([[1.0]])
t = torch.tensor([[0.0]])


def build():
    m = nn.Sequential(nn.Linear(1, 1, bias=False), nn.ReLU(),
                      nn.Linear(1, 1, bias=False), nn.ReLU(),
                      nn.Linear(1, 1, bias=False))
    with torch.no_grad():
        m[0].weight.fill_(2.0); m[2].weight.fill_(3.0); m[4].weight.fill_(-1.0)
    return m


model = build()
crit = nn.MSELoss()
opt = torch.optim.SGD(model.parameters(), lr=0.01)
rows = []
for epoch in range(100):
    loss = crit(model(x), t)
    opt.zero_grad()
    loss.backward()
    opt.step()
    rows.append((epoch + 1, model(x).item(), loss.item(),
                 model[0].weight.item(), model[2].weight.item(), model[4].weight.item()))
for e in (1, 2, 3, 5, 8, 11, 15, 21, 31, 51, 100):
    r = rows[e - 1]
    print(f"Epoch {r[0]:3d} | 预测 {r[1]:9.4f} | 损失 {r[2]:.8f} | w=({r[3]:+.4f},{r[4]:+.4f},{r[5]:+.4f})")

print("\n=== B 改学习率 ===")
for lr in (0.001, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5):
    m = build()
    o = torch.optim.SGD(m.parameters(), lr=lr)
    first = None
    for e in range(200):
        L = crit(m(x), t)
        o.zero_grad(); L.backward(); o.step()
        if first is None:
            first = (m(x).item(), L.item())
        if torch.isnan(L) or L > 1e12:
            print(f"  lr={lr:<6} 第 {e+1} 轮炸掉：损失 {L.item():.3e}")
            break
    else:
        print(f"  lr={lr:<6} 200 轮后损失 {crit(m(x), t).item():.3e}  第1轮后预测 {first[0]:+.4f}")

print("\n=== C 去掉 ReLU（三层纯线性）会不会等价于一层 ===")
lin = nn.Sequential(nn.Linear(1, 1, bias=False), nn.Linear(1, 1, bias=False),
                    nn.Linear(1, 1, bias=False))
with torch.no_grad():
    lin[0].weight.fill_(2.0); lin[1].weight.fill_(3.0); lin[2].weight.fill_(-1.0)
print("  三层线性在 x=1 上的输出:", lin(x).item(), "（2×3×(-1) = -6，一步等效）")
o = torch.optim.SGD(lin.parameters(), lr=0.01)
for e in range(200):
    L = crit(lin(x), t)
    o.zero_grad(); L.backward(); o.step()
print(f"  三层线性训练 200 轮后：w=( {lin[0].weight.item():+.4f}, {lin[1].weight.item():+.4f},"
      f" {lin[2].weight.item():+.4f} ) 乘积 = {lin[0].weight.item()*lin[1].weight.item()*lin[2].weight.item():+.6f}"
      f" 损失 {crit(lin(x), t).item():.3e}")

print("\n=== D 死 ReLU：把 w1 设成负得让第一层恒 0 ===")
m = build()
with torch.no_grad():
    m[0].weight.fill_(-1.0)
o = torch.optim.SGD(m.parameters(), lr=0.01)
for e in range(50):
    L = crit(m(x), t)
    o.zero_grad(); L.backward(); o.step()
g0 = m[0].weight.grad.item() if m[0].weight.grad is not None else float('nan')
print(f"  50 轮后 w1={m[0].weight.item():+.4f}（还是 -1，没被更新） 最后损失 {L.item():.6f}"
      f" 第一轮前向 = {m(x).item():.6f}")

print("\n=== E Softmax 不减最大值会不会溢出 ===")
for mx in (50, 100, 800, 1000):
    s = np.array([mx, mx - 1.0, mx - 2.0])
    naive = np.exp(s) / np.exp(s).sum()
    stable = np.exp(s - s.max()) / np.exp(s - s.max()).sum()
    print(f"  打分最大 {mx:>4}：不减 max → {naive}   减了 max → {stable.round(3)}")

print("\n=== F 换个数自己走一遍（三层小网络手算核对）===")
W1, W2, W3 = 1.5, -2.0, 0.5
xin = 2.0
z1 = W1 * xin; h1 = max(z1, 0)
z2 = W2 * h1;  h2 = max(z2, 0)
yout = W3 * h2
print(f"  x={xin}, w=({W1},{W2},{W3}) → z1={z1} h1={h1} → z2={z2} h2={h2} → y={yout}")
m2 = nn.Sequential(nn.Linear(1, 1, bias=False), nn.ReLU(),
                   nn.Linear(1, 1, bias=False), nn.ReLU(),
                   nn.Linear(1, 1, bias=False))
with torch.no_grad():
    m2[0].weight.fill_(W1); m2[2].weight.fill_(W2); m2[4].weight.fill_(W3)
print("  torch 前向:", m2(torch.tensor([[xin]])).item())

print("\n=== G 初始化尺度的方差轨迹（正文那段）===")
rng = np.random.default_rng(0)
d = 512
xs = rng.standard_normal(d)
for name, std in [("std=1.0   ", 1.0), ("std=0.01  ", 0.01), ("std=1/√512", 1 / np.sqrt(512))]:
    v = xs.copy(); tr = [float(np.var(v))]
    for _ in range(6):
        W = rng.standard_normal((d, d)) * std
        v = W @ v
        tr.append(float(np.var(v)))
    print(f"  {name} 第0层 {tr[0]:.2f} → 第3层 {tr[3]:.2e} → 第6层 {tr[6]:.2e}")
