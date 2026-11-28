# 4.12 思考预算的边际收益：每一倍成本换到多少正确率
import math
from math import comb


def q_of(think, q0, amp, tau):
    return q0 + amp * (1 - math.exp(-think / tau)) if tau else q0


print('\n③ 思考预算换正确率，顺带看每一倍成本换到多少')
print('  q^n 是各步独立、每步同一 q 时的全步骤正确率，不等同于真实端到端正确率。')




print(f"{'思考 token':>12}{'单步 q':>9}{'8 步全对':>12}{'总 token':>11}{'成本倍数':>9}{'边际增益/倍':>13}")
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
