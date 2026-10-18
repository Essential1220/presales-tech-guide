# 4.12 长链为什么难：端到端正确率是每步正确率的连乘
import math
from math import comb


print('① 端到端正确率 ≈ 每步正确率的连乘（演示口径：各步独立）')
print(f"{'步数 n':>8}" + ''.join(f"{'q=%.2f' % q:>10}" for q in (0.80, 0.90, 0.95, 0.98)))
for n in (1, 2, 4, 8, 16, 32):
    print(f"{n:>8}" + ''.join(f'{q ** n:>10.3f}' for q in (0.80, 0.90, 0.95, 0.98)))


# 4.12 思考预算的边际收益：每一倍成本换到多少正确率
import math
from math import comb


def q_of(think, q0, amp, tau):
    return q0 + amp * (1 - math.exp(-think / tau)) if tau else q0


print('\n③ 思考预算换正确率，顺带看每一倍成本换到多少')




print(f"{'思考 token':>12}{'单步 q':>9}{'8 步端到端':>12}{'总 token':>11}{'成本倍数':>9}{'边际增益/倍':>13}")
rows = []
for think in (0, 200, 800, 3000, 12000):
    q = q_of(think, 0.90, 0.08, 3000)
    rows.append((think, q, q ** 8, 600 + think))
base, prev_e, prev_cost = rows[0][3], rows[0][2], 1.0
for think, q, e, total in rows:
    mult = total / base
    marg = '—' if think == 0 else f'+{(e - prev_e) / (mult - prev_cost):.3f}'
    print(f"{think:>12,}{q:>9.3f}{e:>12.3f}{total:>11,}{mult:>9.1f}x{marg:>13}")
    prev_e, prev_cost = e, mult


# 4.12 预算固定：想一次还是想几次，取决于思考能不能抬高每步质量
import math
from math import comb


def q_of(think, q0, amp, tau):
    return q0 + amp * (1 - math.exp(-think / tau)) if tau else q0


def vote(p, k):
    """k 次独立采样取多数；偶数 k 时平票按抛硬币算（一半概率对）"""
    hi = k // 2
    pr = sum(comb(k, i) * p ** i * (1 - p) ** (k - i) for i in range(hi + 1, k + 1))
    if k % 2 == 0:
        pr += 0.5 * comb(k, hi) * p ** hi * (1 - p) ** hi
    return pr


print('\n④ 预算锁死在 12,600 token，怎么花最好')


def vote(p, k):
    """k 次独立采样取多数；偶数 k 时平票按抛硬币算（一半概率对）"""
    hi = k // 2
    pr = sum(comb(k, i) * p ** i * (1 - p) ** (k - i) for i in range(hi + 1, k + 1))
    if k % 2 == 0:
        pr += 0.5 * comb(k, hi) * p ** hi * (1 - p) ** hi
    return pr


BUDGET = 12600
for tag, q0, amp, tau in (('情形 A：多想能显著提高每步质量（amp .08, tau 3000）', 0.90, .08, 3000),
                          ('情形 B：思考几乎不涨质量（amp .005, tau 50）', 0.94, .005, 50)):
    print(f"  {tag}")
    print(f"    {'次数 k':>7}{'每次思考':>10}{'单次正确率':>12}{'投票后正确率':>14}{'token 花费':>12}")
    best = None
    for k in (1, 3, 6, 11):
        per = BUDGET / k - 600
        if per < 0:
            continue
        p1 = q_of(per, q0, amp, tau) ** 8
        eff = p1 if k == 1 else vote(p1, k)
        print(f"    {k:>7}{per:>10,.0f}{p1:>12.3f}{eff:>14.3f}{(600 + per) * k:>12,.0f}")
        if best is None or eff > best[1]:
            best = (k, eff)
    print(f"    → 这组参数下最优是 k = {best[0]} 次，正确率 {best[1]:.3f}")

print('\n  结论不能背：取决于“多想”能不能真的抬高每步质量。')
print('  判别办法是做一条曲线——同一批题扫思考预算（0 / 1k / 4k / 16k）画准确率—成本曲线：')
print('  斜率明显就买长想；几乎是平的，说明这个模型不会“想”，只能花钱买样本多样性去投票。')
