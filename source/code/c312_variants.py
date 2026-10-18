# -*- coding: utf-8 -*-
"""3.12 变体实测：位置指纹的维度效应、因果掩码改成 0 / 改成下三角会怎样。"""
import torch, math, io, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')


def make_pe(d, N):
    pe = torch.zeros(N, d)
    pos = torch.arange(N).unsqueeze(1).float()
    i = torch.arange(0, d, 2).float()
    div = torch.exp(-math.log(10000.0) * i / d)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


cs = torch.nn.functional.cosine_similarity
print('=== A 正文口径复跑（d=16, N=50）===')
pe = make_pe(16, 50)
print('  矩阵', tuple(pe.shape), '| pos3-pos4 %.3f | pos3-pos30 %.3f'
      % (cs(pe[3], pe[4], dim=0), cs(pe[3], pe[30], dim=0)))

print('\n=== B 换个数：d 从 16 涨到 512（真实模型的维度）===')
for d in (16, 64, 512):
    p = make_pe(d, 60)
    row = [round(float(cs(p[3], p[3 + k], dim=0)), 3) for k in (1, 2, 5, 10, 27)]
    print(f'  d={d:<4} pos3 与 pos(3+k)：k=1 {row[0]}｜k=2 {row[1]}｜k=5 {row[2]}｜k=10 {row[3]}｜k=27 {row[4]}')

print('\n=== C 换个数：掩码改成 diagonal=2（每个词少看一个前词）===')
torch.manual_seed(0)
N2 = 4
sc = torch.randn(N2, N2)
for diag in (1, 2):
    m = torch.triu(torch.ones(N2, N2), diagonal=diag).bool()
    A = sc.masked_fill(m, float('-inf')).softmax(-1)
    print(f'  diagonal={diag}:')
    print('   ', A.numpy().round(3).tolist())

print('\n=== D 改哪会坏 1：把 -inf 换成 0（"填 0 就是屏蔽"这个错觉）===')
torch.manual_seed(0)
sc = torch.randn(N2, N2)
m = torch.triu(torch.ones(N2, N2), diagonal=1).bool()
A0 = sc.masked_fill(m, 0.0).softmax(-1)
print('   填 0 之后的权重:')
print('   ', A0.numpy().round(3).tolist())
print('   上三角（本该看不见未来）合计泄漏:', round(float(A0[m].sum()), 4),
      '｜第一行分给未来的权重:', [round(float(v), 3) for v in A0[0, 1:].tolist()])
Ainf = sc.masked_fill(m, float('-inf')).softmax(-1)
print('   对比 -inf 版上三角合计:', round(float(Ainf[m].sum()), 8))

print('\n=== E 改哪会坏 2：把 diagonal=1 写成 0（连自己也屏蔽掉）===')
torch.manual_seed(0)
sc = torch.randn(N2, N2)
m0 = torch.triu(torch.ones(N2, N2), diagonal=0).bool()   # 对角线也算"未来"→ 第一个词谁都不能看
with torch.no_grad():
    A = sc.masked_fill(m0, float('-inf')).softmax(-1)
print('   权重:', A.numpy().round(3).tolist())
print('   第一行:', A[0].tolist(), '｜是否出现 nan:', bool(torch.isnan(A).any()),
      '｜nan 的个数:', int(torch.isnan(A).sum()))

print('\n=== F 改哪会坏 3：忘记 .bool() ===')
try:
    torch.randn(4, 4).masked_fill(torch.triu(torch.ones(4, 4), diagonal=1), float('-inf'))
except RuntimeError as e:
    print('   RuntimeError:', str(e)[:110])
