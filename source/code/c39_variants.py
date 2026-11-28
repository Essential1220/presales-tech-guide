# -*- coding: utf-8 -*-
"""3.9 变体实测：三种 Cell 的参数量公式、梯度随步数/尺度怎么变。"""
import torch, torch.nn as nn, io, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

print('=== A 参数量：公式 vs PyTorch ===')
for name, cell in (('RNN', nn.RNN), ('GRU', nn.GRU), ('LSTM', nn.LSTM)):
    m = cell(8, 16, batch_first=True)
    n = sum(p.numel() for p in m.parameters())
    g = {'RNN': 1, 'GRU': 3, 'LSTM': 4}[name]
    formula = g * (16 * 8) + g * (16 * 16) + 2 * g * 16
    print(f'  {name:5} 实测 {n:5,}  公式 {g}×(16×8)+{g}×(16×16)+2×{g}×16 = {formula:,}  = {g}× RNN 的 416 = {g*416:,}')

print('\n=== B 换个数：hidden 从 16 变 32 / 输入 8 变 64 ===')
for i, h in ((8, 16), (8, 32), (64, 16), (64, 512)):
    r = sum(p.numel() for p in nn.RNN(i, h, batch_first=True).parameters())
    l = sum(p.numel() for p in nn.LSTM(i, h, batch_first=True).parameters())
    print(f'  input={i:<4} hidden={h:<5} RNN {r:>9,}  LSTM {l:>10,}  比值 {l / r:.2f}')

print('\n=== C 梯度沿时间链：步数 T 与初始化 scale 的影响 ===')
print('scale 不保证逐步收缩或放大；加法主干是残差链，不是完整 LSTM。')


def grad_through_time(mode, scale, T, d=8, fn='tanh'):
    torch.manual_seed(0)
    W = torch.randn(d, d) * scale / d ** 0.5
    x = torch.randn(T, d)
    h0 = torch.zeros(d, requires_grad=True)
    h = h0
    for t in range(T):
        act = torch.tanh(W @ h + x[t]) if fn == 'tanh' else torch.relu(W @ h + x[t])
        h = act if mode == 'chain' else h + act
    h.sum().backward()
    return h0.grad.norm().item()


for scale in (0.8, 1.1):
    for T in (10, 20, 40, 80):
        c = grad_through_time('chain', scale, T)
        a = grad_through_time('add', scale, T)
        print(f'  scale={scale} T={T:<3} 普通链 {c:.3e}   残差链 {a:.4f}')

print('\n=== D 把 scale 拉到很大（3 / 5 / 8）会怎样 ===')
for scale in (3.0, 5.0, 8.0):
    c = grad_through_time('chain', scale, 40)
    a = grad_through_time('add', scale, 40)
    print(f'  W scale={scale}: 乘法链梯度 {c:.3e}   加法主干 {a:.3e}')

print('\n=== E 把 tanh 换成 relu（同一尺度）===')
for fn in ('tanh', 'relu'):
    print(f'  {fn}: scale=0.8 → {grad_through_time("chain", 0.8, 40, fn=fn):.3e}｜'
          f'scale=1.1 → {grad_through_time("chain", 1.1, 40, fn=fn):.3e}｜'
          f'残差 scale=0.8 → {grad_through_time("add", 0.8, 40, fn=fn):.4f}')

print('\n=== F 真实 nn.RNN 的隐状态会不会饱和（tanh 输出贴 ±1 的比例）===')
torch.manual_seed(0)
cell = nn.RNN(8, 16, batch_first=True)
with torch.no_grad():
    W = cell.weight_hh_l0
    for scale in (0.3, 1.0, 3.0):
        cell.weight_hh_l0.copy_(torch.randn(16, 16) * scale)
        out, _ = cell(torch.randn(1, 60, 8))
        v = out.detach().abs()
        print(f'  ‖W_hh‖ 尺度 {scale}: 隐状态 |h|>0.99 的格子占 {(v > 0.99).float().mean():.1%}'
              f'｜最大 |h| {v.max():.4f}')
