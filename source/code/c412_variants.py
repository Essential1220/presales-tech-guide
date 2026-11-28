# -*- coding: utf-8 -*-
"""c412_variants.py —— 4.12 的「换个数自己走一遍」与「改哪会坏」实测脚本。

口径与 4.12 正文三段演示一致。第一段先复现正文数字对账；
最后一段专门复核照实说里"q^n 高估了长链成功率"这句——它是断言，必须量。
"""
import math
from math import comb

BUDGET = 12600


def q_of(think, q0, amp, tau):
    return q0 + amp * (1 - math.exp(-think / tau)) if tau else q0


def vote(p, k):
    """k 次独立采样取多数；偶数 k 时平票按抛硬币算（一半概率对）"""
    hi = k // 2
    pr = sum(comb(k, i) * p ** i * (1 - p) ** (k - i) for i in range(hi + 1, k + 1))
    if k % 2 == 0:
        pr += 0.5 * comb(k, hi) * p ** hi * (1 - p) ** hi
    return pr


# ────────────────────────── ① 对账 ──────────────────────────
print('【对账】正文①/③/④ 的数字先复现一遍')
print('  q^n 为各步独立、每步同一 q 下的全步骤正确率，不等同于真实端到端正确率。')
print('  投票采用独立二元对错多数模型，偶数次平票随机判定；实际需评估单次正确率与相关性。')
print('  ① q^n：', ' '.join(f'{0.90 ** n:.3f}' for n in (1, 2, 4, 8, 16, 32)), '（正文 0.900 0.810 0.656 0.430 0.185 0.034）')
print('  ③ 预算表：')
rows = []
for think in (0, 200, 800, 3000, 12000):
    q = q_of(think, 0.90, 0.08, 3000)
    rows.append((think, q, q ** 8, 600 + think))
base, prev_e, prev_cost = rows[0][3], rows[0][2], 1.0
for think, q, e, total in rows:
    mult = total / base
    marg = '—' if think == 0 else f'+{(e - prev_e) / (mult - prev_cost):.3f}'
    print(f'    think={think:>6,}  q={q:.3f}  全步骤正确率={e:.3f}  成本={mult:>5.1f}x  边际={marg}')
    prev_e, prev_cost = e, mult
print('  ④ 预算 12,600 拆 k 次：')
for tag, q0, amp, tau in (('A amp=.08 tau=3000', 0.90, .08, 3000), ('B amp=.005 tau=50', 0.94, .005, 50)):
    for k in (1, 3, 6, 11):
        per = BUDGET / k - 600
        p1 = q_of(per, q0, amp, tau) ** 8
        eff = p1 if k == 1 else vote(p1, k)
        print(f'    {tag}  k={k:>2}  每次思考={per:>7,.0f}  单次={p1:.3f}  投票后={eff:.3f}')

# ────────────────────────── ② 换个数 ──────────────────────────
print('\n【换个数 1】单步质量 q0 换成 0.80 / 0.95，长链怎么塌')
for q0 in (0.80, 0.90, 0.95, 0.98):
    print(f'  q0={q0:.2f}  8 步全步骤正确率={q0 ** 8:.3f}  32 步={q0 ** 32:.3f}')
print(f'  → 与 q0 无关的门槛：想让 32 步全步骤正确率 ≥0.5，单步必须 ≥0.5^(1/32)={0.5 ** (1 / 32):.4f}'
      f'（0.95 只够走 13 步：0.95^13={0.95 ** 13:.3f}）')

print('\n【换个数 2】预算从 12,600 改成 6,000 / 25,200，最优 k 会不会挪')
for budget in (6000, 12600, 25200):
    for tag, q0, amp, tau in (('A', 0.90, .08, 3000), ('B', 0.94, .005, 50)):
        best = None
        line = []
        for k in (1, 3, 6, 11):
            per = budget / k - 600
            if per < 0:
                continue
            p1 = q_of(per, q0, amp, tau) ** 8
            eff = p1 if k == 1 else vote(p1, k)
            line.append(f'k={k}:{eff:.3f}')
            if best is None or eff > best[1]:
                best = (k, eff)
        print(f'  预算 {budget:>6,} 情形 {tag}：' + '  '.join(line) + f'  → 最优 k={best[0]}（{best[1]:.3f}）')

print('\n【换个数 3】问题步数 n 从 8 改成 4 / 16，"想一次 vs 想几次"会翻吗（预算 12,600）')
for n in (4, 8, 16):
    for tag, q0, amp, tau in (('A', 0.90, .08, 3000), ('B', 0.94, .005, 50)):
        best = None
        line = []
        for k in (1, 3, 6, 11):
            per = BUDGET / k - 600
            p1 = q_of(per, q0, amp, tau) ** n
            eff = p1 if k == 1 else vote(p1, k)
            line.append(f'k={k}:{eff:.3f}')
            if best is None or eff > best[1]:
                best = (k, eff)
        print(f'  n={n:>2} 情形 {tag}：' + '  '.join(line) + f'  → 最优 k={best[0]}（{best[1]:.3f}）')

# ────────────────────────── ③ 改哪会坏 ──────────────────────────
print('\n【改哪会坏 1】vote() 漏掉偶数 k 的平票项')


def vote_bad(p, k):
    hi = k // 2
    return sum(comb(k, i) * p ** i * (1 - p) ** (k - i) for i in range(hi + 1, k + 1))


for k in (3, 6, 11):
    p1 = q_of(BUDGET / k - 600, 0.94, .005, 50) ** 8
    print(f'  情形 B k={k:>2}  单次={p1:.3f}  正确投票={vote(p1, k):.3f}  漏平票={vote_bad(p1, k):.3f}'
          f'  差={vote(p1, k) - vote_bad(p1, k):+.4f}')

print('\n【改哪会坏 2】故意保留的无效概率演示：q0 + amp > 1 时可能越界；越界值不是有效正确率')
for q0, amp in ((0.90, 0.08), (0.95, 0.08), (0.98, 0.08), (0.95, 0.20)):
    qv = q_of(12000, q0, amp, 3000)
    print(f'  q0={q0:.2f} amp={amp:.2f}：think=12000 时 q={qv:.4f}  8 步全步骤正确率={qv ** 8:.4f}'
          + ('   ← 正确率 > 1，荒谬' if qv > 1 else ''))
print('  → q_of 只是加了个饱和增量，没有 min(1, …) 上限。系数一调大就产出"概率大于 1"，')
print('    后面所有投票、边际收益的数字跟着一起荒谬——演示公式也要守住概率的定义域。')

print('\n【改哪会坏 3】把"各步独立"这个假设松开，q^n 到底是高估还是低估')
print('  三种结构，各 20 万次蒙特卡洛（名义 q=0.90、n=8）：')
import random

random.seed(1212)
q, n, T = 0.90, 8, 200000


def mc(model):
    all_ok = final_ok = step_ok = 0
    for _ in range(T):
        if model == '独立':
            steps = [random.random() < q for _ in range(n)]
        elif model == '共同难度':
            p = 0.98 if random.random() < 0.5 else 0.82        # 均值恰为 0.90
            steps = [random.random() < p for _ in range(n)]
        else:                                                   # 误差传播：一错则后续对率减半
            steps, prev_ok = [], True
            for _ in range(n):
                p = q if prev_ok else q / 2
                ok = random.random() < p
                steps.append(ok)
                prev_ok = ok
        if all(steps):
            all_ok += 1
        if steps[-1]:                                           # 最后一步对 = 最终答案对（演示口径）
            final_ok += 1
        step_ok += sum(steps)
    return all_ok / T, final_ok / T, step_ok / (T * n)


for model in ('独立', '共同难度', '误差传播'):
    a, f, s = mc(model)
    print(f'    {model:<6} 每步都对={a:.3f}｜平均单步正确率={s:.3f}｜按它重算 q̄^8={s ** 8:.3f}'
          f'｜最终答案对={f:.3f}')
