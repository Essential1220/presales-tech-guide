# -*- coding: utf-8 -*-
"""3.11 变体实测：缩放 ÷√d 到底防什么、头数改不改参数量、N×N 表涨多大。"""
import torch, torch.nn as nn, io, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
torch.manual_seed(0)

print('=== A 正文口径复跑（N=5, d_k=64）===')
N, d_k = 5, 64
Q, K, V = torch.randn(N, d_k), torch.randn(N, d_k), torch.randn(N, d_k)
A = (Q @ K.T / d_k ** 0.5).softmax(-1)
print('  权重矩阵', tuple(A.shape), '每行和', [round(s, 3) for s in A.sum(-1).tolist()],
      '｜最大权重', round(float(A.max()), 3))

print('\n=== B 改哪会坏：去掉 ÷√d 缩放，看维度 d 越大越塌 ===')
for d in (16, 64, 256, 1024):
    torch.manual_seed(1)
    q, k = torch.randn(N, d), torch.randn(N, d)
    raw = (q @ k.T).softmax(-1)            # 不缩放
    sca = (q @ k.T / d ** 0.5).softmax(-1)  # 缩放
    print(f'  d={d:<5} 不缩放：每行最大权重均值 {raw.max(-1).values.mean():.3f}'
          f'｜缩放后 {sca.max(-1).values.mean():.3f}'
          f'｜分数原始标准差 {float((q @ k.T).std()):.2f}')

print('\n=== C 换个数：头数从 8 改到 16 / 1，参数量变不变 ===')
for h in (1, 8, 16, 32):
    m = nn.MultiheadAttention(512, h, batch_first=True)
    print(f'  d_model=512, num_heads={h:<3} 参数量 {sum(p.numel() for p in m.parameters()):,}'
          f'｜每头维度 {512 // h}')

print('\n=== D 换个数：d_model 涨到 1024 / 4096 ===')
for dm in (512, 1024, 4096):
    m = nn.MultiheadAttention(dm, 8, batch_first=True)
    n = sum(p.numel() for p in m.parameters())
    formula = 4 * dm * dm + 4 * dm
    print(f'  d_model={dm:<5} 实测 {n:,}｜公式 4×d²+4d = {formula:,}｜每层注意力权重表(长 {1024}) {1024 * 1024 * 8:,} 格')

print('\n=== E N×N 这张表随序列长度怎么涨（batch=1、8 头、float32）===')
for Nseq in (128, 512, 1024, 4096, 8192):
    w = torch.randn(1, 8, Nseq, Nseq)
    print(f'  N={Nseq:<5} 权重 {w.numel():>13,} 格 = {w.numel() * 4 / 1024 / 1024:8.1f} MB'
          f'｜相对 N=1024 是 {(Nseq / 1024) ** 2:.2f} 倍')

print('\n=== F 忘记 .T 的形状报错 ===')
try:
    _ = (Q @ K / d_k ** 0.5).softmax(-1)
except RuntimeError as e:
    print('  Q @ K（忘记 .T）:', e)
