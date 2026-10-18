# -*- coding: utf-8 -*-
"""c411_variants.py —— 4.11 的「换个数自己走一遍」与「改哪会坏」实测脚本。

口径与 4.11 正文里的三段演示完全一致（同一损失形状、同一玩具语料、同一汉明距离口径）。
第一段先复现正文已有的数字做对账；对不上就是口径漂了，后面的变体全部作废。
"""
import hashlib
import math
import random

import numpy as np

# 演示口径与系数均为教学用途，不是任何论文的拟合值。
E, A, B = 1.69, 400.0, 400.0


def loss(N, D, a=0.34, A_=None, B_=None):
    A_ = A if A_ is None else A_
    B_ = B if B_ is None else B_
    return E + A_ / N ** a + B_ / D ** a


def best_split(C, a=0.34, A_=None, B_=None, step=20):
    """固定算力 C，扫描 N 找损失最小的分配。step 是每十倍里的格点数。"""
    grid = [10 ** e for e in [x / step for x in range(2 * step, 13 * step)]]
    best = min(grid, key=lambda N: loss(N, C / 6 / N, a, A_, B_))
    return best, C / 6 / best


# ────────────────────────── ① 对账：正文①/①b 的数字必须先复现 ──────────────────────────
print('【对账】正文①/①b 的数字先复现一遍')
print(f"{'算力 C':>9}{'最优参数 N':>13}{'最优数据 D':>12}{'D/N':>7}{'N/C^0.5':>10}{'D/C^0.5':>10}")
for C in (1e20, 1e23):
    N, D = best_split(C)
    print(f"{C:>9.0e}{N:>13.2e}{D:>12.2e}{D/N:>7.2f}{N/math.sqrt(C):>10.2f}{D/math.sqrt(C):>10.2f}")
C = 1e23
Nb, Db = best_split(C)
print(f'  C={C:.0e} 最优 L={loss(Nb, Db):.4f}（正文 1.8235）；N=100 倍时 L={loss(Nb*100, Db/100):.4f}'
      f'（正文 2.0208）')

# ────────────────────────── ② 换个数：动损失形状的两个旋钮 ──────────────────────────
print('\n【换个数】A、B 不相等 / 指数从 0.34 换成 0.5，看哪一列稳、哪一列不稳')
print(f"{'损失形状':<26}{'最优 N':>11}{'最优 D':>11}{'D/N':>9}{'N/C^0.5':>10}")
for a, A_, B_ in ((0.34, 400.0, 400.0), (0.34, 400.0, 100.0), (0.34, 100.0, 400.0),
                  (0.50, 400.0, 400.0), (0.50, 400.0, 100.0), (0.20, 400.0, 100.0)):
    N, D = best_split(1e23, a, A_, B_)
    print(f'  α={a:<5} A={A_:<6.0f} B={B_:<6.0f}{N:>11.2e}{D:>11.2e}{D/N:>9.4f}{N/math.sqrt(1e23):>10.3f}')
print('  → 要盯的是最后两列的"稳"和第三列的"不稳"：')

print('\n【换个数】D/N 的理论值 (B/A)^(1/α) 对一下（斜体数是对不上的信号）')
for a, A_, B_ in ((0.34, 400.0, 400.0), (0.34, 400.0, 100.0), (0.50, 400.0, 100.0), (0.20, 400.0, 100.0)):
    N, D = best_split(1e23, a, A_, B_)
    print(f'  α={a:<5} A={A_:<6.0f} B={B_:<6.0f}  实测 D/N={D/N:>8.4f}  理论 (B/A)^(1/α)={(B_/A_)**(1/a):>8.4f}')

# ────────────────────────── ③ 改哪会坏：网格太粗 / 权重和不等于 1 ──────────────────────────
print('\n【改哪会坏 1】把搜 N 的网格从每十倍 20 格改成每十倍 2 格')
for step in (20, 4, 2):
    N, D = best_split(1e23, step=step)
    print(f'  每十倍 {step:>2} 格：最优 N={N:.2e}、D={D:.2e}、L={loss(N, D):.4f}')
print('  → 网格一粗，最优点只能落在格子上，报出来的"最优"带着格点误差。')
print('    论文里给的最优分配是连续解出来的，不是扫出来的——扫出来的数别当精确值引用。')

print('\n【改哪会坏 2】配比权重之和不等于 1')
doms = ['通用网页', '书籍百科', '代码', '中文语料', '行业专业']


def dom_loss(D, floor, scale):
    return None if D <= 0 else floor + scale / (D ** 0.08)


for tag, mix in (('正文的调整后 [.30,.15,.25,.20,.10]', [.30, .15, .25, .20, .10]),
                ('写错成   [.30,.15,.25,.20,.20]', [.30, .15, .25, .20, .20]),
                ('写错成   [.30,.15,.25,.20,.05]', [.30, .15, .25, .20, .05])):
    D_total = 2e11
    got = sum(D_total * m for m in mix)
    print(f'  {tag}｜权重和={sum(mix):.2f}｜实际发出去 {got/1e9:.0f}B token（预算 {D_total/1e9:.0f}B，差 {(got-D_total)/1e9:+.0f}B）')

print('\n【改哪会坏 3】dom_loss 的边界写成 D < 0（漏掉等号），权重给 0 的那个领域会怎样')


def dom_loss_bad(D, floor, scale):
    return None if D < 0 else floor + scale / (D ** 0.08)


print(f'  正文写法 D<=0 → 返回 None：{dom_loss(0.0, 1.6, 6.0)}')
try:
    dom_loss_bad(0.0, 1.6, 6.0)
    print('  坏写法 D=0 竟然没抛错（不该出现）')
except ZeroDivisionError as e:
    print(f'  坏写法 D=0 直接 ZeroDivisionError: {e}')
print('  → 边界里那个等号不是可有可无：默认配比的"行业专业"权重正好是 0，')
print('    D 精确等于 0，漏掉等号就会在最普通的那一格配置上崩掉。')
