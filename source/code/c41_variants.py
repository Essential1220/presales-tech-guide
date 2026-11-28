# -*- coding: utf-8 -*-
"""4.1 变体实测：幂律外推的准确度从哪来、什么时候会骗人（噪声点、不可约项、拟合点数）。"""
import numpy as np, io, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

C = np.array([1e17, 1e18, 1e19, 1e20])
L = 3.2 * C ** (-0.05)
k, b = np.polyfit(np.log(C[:3]), np.log(L[:3]), 1)
pred = np.exp(k * np.log(C[3]) + b)
print('=== A 正文口径复跑 ===')
print(f'   拟合 L ≈ {np.exp(b):.2f}·C^({k:.4f})｜外推 {pred:.4f}｜真值 {L[3]:.4f}｜误差 {abs(pred-L[3])/L[3]*100:.2f}%')
print(f'   手算真值：(10^20)^0.05 = 10^1 = 10 → 3.2/10 = {3.2/10}')
print(f'   减半代价 2^(1/|k|) = 2^{1/abs(k):.0f} = {2**(1/abs(k)):,.0f}')

print('\n=== B 换个数：指数取 -0.1 / -0.07（教学假设）时的减半代价 ===')
for a in (0.05, 0.07, 0.10):
    print(f'   |α|={a}: 损失减半 → 计算量 × 2^{1/a:.1f} = {2**(1/a):,.0f} 倍')

print('\n=== C 改哪会坏 1：拟合只用 2 个点（噪声全被吸收）===')
NOISE = np.array([1.05, 0.95, 1.03, 0.97])
for npts in (2, 3, 4):
    Ln = L * NOISE                                        # 每点 ±3~5% 量级的测量噪声
    kk, bb = np.polyfit(np.log(C[:npts]), np.log(Ln[:npts]), 1)
    pp = float(np.exp(kk * np.log(C[3]) + bb))
    err = abs(pp - L[3]) / L[3] * 100
    print(f'   用前 {npts} 点拟合（带噪声）：斜率 {kk:.4f}，预测 1e20 = {pp:.4f}（真值 {L[3]:.4f}），误差 {err:.2f}%')

print('\n=== D 改哪会坏 2：曲线带"不可约损失项"时，纯幂律外推会严重乐观 ===')
L0 = 0.12
Lreal = L0 + 3.2 * C ** (-0.05)
print('   真实损失（含下限 0.12）:', np.round(Lreal, 4).tolist())
kk, bb = np.polyfit(np.log(C[:3]), np.log(Lreal[:3]), 1)
pp = np.exp(kk * np.log(C[3]) + bb)
print(f'   用前 3 点按纯幂律拟合：斜率 {kk:.4f}，外推 1e20 = {pp:.4f}｜真实 = {Lreal[3]:.4f}｜低估 {(1-pp/Lreal[3])*100:.1f}%')
for mult in (1e3, 1e6, 1e20):
    cp = C[3] * mult
    pr = np.exp(kk * np.log(cp) + bb)
    tr = L0 + 3.2 * cp ** (-0.05)
    print(f'   计算量 ×{mult:>6,.0f}：纯幂律预测 {pr:.4f}（甚至 {pr:.3f}）｜真实 {tr:.4f} → 高估了收益 {abs(pr-tr)/tr*100:.1f}%')

print('\n=== E 改哪会坏 3：把 2^(1/|k|) 写成 2^|k| ===')
print(f'   正确 2^(1/0.05) = {2**(1/0.05):,.0f} 倍｜写错 2^0.05 = {2**0.05:.3f} 倍 → 差 {2**(1/0.05)/(2**0.05):,.0f} 倍')
