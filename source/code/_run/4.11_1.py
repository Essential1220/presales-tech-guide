# 4.11 算力账：固定预算下扫出最优的参数量与数据量
import math

# 演示口径与系数均为教学用途，不是任何论文的拟合值。

# 演示用的损失形状（系数为教学口径）：L = E + A/N^0.34 + B/D^0.34
# 算力口径：训练一次 C ≈ 6 · N · D，所以给定 C，N 和 D 只能二选一地互相牵制
E, A, B = 1.69, 400.0, 400.0


def loss(N, D):
    return E + A / N ** 0.34 + B / D ** 0.34


def best_split(C):
    """固定算力 C，扫描 N 找损失最小的分配"""
    grid = [10 ** e for e in [x / 20 for x in range(40, 260)]]
    best = min(grid, key=lambda N: loss(N, C / 6 / N))
    return best, C / 6 / best


print('① 固定算力 C，把 N 扫一遍找最优分配')
print(f"{'算力 C':>9}{'最优参数 N':>13}{'最优数据 D':>12}{'D/N':>7}{'N/C^0.5':>10}{'D/C^0.5':>10}")
prev = None
for C in (1e20, 1e21, 1e22, 1e23, 1e24):
    N, D = best_split(C)
    print(f"{C:>9.0e}{N:>13.2e}{D:>12.2e}{D/N:>7.2f}{N/math.sqrt(C):>10.2f}{D/math.sqrt(C):>10.2f}")
print('  → 关键读法：算力每翻 10 倍，最优的 N 和 D 各自只涨约 √10≈3.16 倍，')
print('    也就是最后一列几乎是常数——参数和数据必须一起涨，只堆一头就是浪费算力。')

C = 1e23
Nb, Db = best_split(C)
print(f'\n①b 不照着最优分配来，亏多少（C = {C:.0e}，最优 N = {Nb:.2e}、D = {Db:.2e}、L = {loss(Nb, Db):.4f}）')
for mult in (1e-4, 1e-2, 0.25, 1.0, 4.0, 100.0, 1e4):
    N = Nb * mult
    D = C / 6 / N
    L = loss(N, D)
    tag = ' ← 最优' if abs(mult - 1) < 1e-9 else ''
    print(f"  N = 最优的 {mult:>8.4g} 倍｜D = {D:>9.2e}｜L = {L:.4f}（比最优差 {L - loss(Nb, Db):+.4f}）{tag}")
