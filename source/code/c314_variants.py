# -*- coding: utf-8 -*-
"""3.14 变体实测：自监督出题数量、微调参数账的两个口径、空前缀陷阱。"""
import io, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

text = "白日依山尽"
pairs = [(text[:i], text[i]) for i in range(1, len(text))]
print('=== A 正文口径复跑（4 行输出）===')
for q, a in pairs:
    print(f"看到「{q}」→ 该猜「{a}」")
print("一句 5 个字的话，白送", len(pairs), "道训练题")
backbone = 25_557_032 - (2048 * 1000 + 1000)
head_2cls = 2048 * 2 + 2
print(f"冻结骨干 {backbone:,} 个参数，只训练输出头 {head_2cls:,} 个")
print(f"要学的参数只占全部的 {head_2cls / (backbone + head_2cls):.4%}")
print('   骨干/头 =', round(backbone / head_2cls, 1), '倍')

print('\n=== B 分母的两种口径（正文用前者）===')
for head in (head_2cls, 2048 * 2):
    print(f'   头 {head:,} 个：占"冻完剩下的" {head / (backbone + head):.4%}｜占"原 25,557,032" {head / 25_557_032:.4%}')

print('\n=== C 换个数：整首《登鹳雀楼》===')
full = "白日依山尽黄河入海流欲穷千里目更上一层楼"
p2 = [(full[:i], full[i]) for i in range(1, len(full))]
print('   字数', len(full), '→ 题数', len(p2), '＝ 字数 − 1')
print('   第一题:', p2[0], '｜最后一题前缀长度', len(p2[-1][0]))

print('\n=== D 换个数：类别数 2 / 10 / 1000 ===')
for cls in (2, 10, 1000):
    head = 2048 * cls + cls
    print(f'   {cls:>4} 类：头 {head:,} 个｜占 (骨干+头) {head / (backbone + head):.4%}')

print('\n=== E 改哪会坏：range 从 0 开始 → 空前缀 ===')
p3 = [(text[:i], text[i]) for i in range(0, len(text))]
print('   题数', len(p3), '｜第一题:', f"看到「{p3[0][0]}」→ 该猜「{p3[0][1]}」", '｜前缀长度', len(p3[0][0]))

print('\n=== F 改哪会坏：漏偏置（与 PyTorch 对账用）===')
try:
    import torch.nn as nn
    lin = nn.Linear(2048, 2)
    n = sum(p.numel() for p in lin.parameters())
    print(f'   nn.Linear(2048,2) 实测 {n:,} 个（含偏置 2 个）；只算权重是 {2048 * 2:,} 个，差 {n - 2048 * 2}')
except ImportError as e:
    print('   需要 torch:', e)
