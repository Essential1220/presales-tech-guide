# -*- coding: utf-8 -*-
"""2.7 核实：正文三段代码真实输出 + M 与方差 + 相关性破坏 1/M +
OOB 比例随 n 收敛 + 单树/RF/GBDT 的抖动对照 + 直线拟二次的偏差。"""
import numpy as np

print("=" * 64)
print("① 正文那段代码的真实输出（原样重跑）")
print("=" * 64)
rng = np.random.default_rng(42)

oob_counts = []
for _ in range(2000):
    idx = rng.integers(0, 10, 10)
    oob_counts.append(10 - len(set(idx.tolist())))
print('平均袋外样本数 =', round(np.mean(oob_counts), 2), '/ 10')

single = rng.normal(0, 1, 10000)
means = np.array([rng.normal(0, 1, 200).mean() for _ in range(5000)])
print('单模型方差 =', round(single.var(), 3), ' 200 个取平均后方差 =', round(means.var(), 4))

x = np.array([1, 2, 3, 4])
y = np.array([1.0, 2.0, 8.0, 9.0])


def fit_stump(x, r):
    best = None
    for t in range(1, len(r)):
        left, right = r[:t], r[t:]
        pred = np.concatenate([np.full(t, left.mean()), np.full(len(r) - t, right.mean())])
        sse = float(((r - pred) ** 2).sum())
        if best is None or best[0] > sse:
            best = (sse, t, left.mean(), right.mean())
    return best


F = np.full(4, y.mean())
print('第 0 轮预测 =', F, ' 残差 =', y - F, ' 误差 =', round(float(((y - F) ** 2).mean()), 2))
for k in (1, 2):
    r = y - F
    sse, t, lv, rv = fit_stump(x, r)
    bump = np.concatenate([np.full(t, lv), np.full(4 - t, rv)])
    F = F + bump
    print('第', k, '轮切分点 x =', x[t - 1], '左叶 =', round(lv, 2), '右叶 =', round(rv, 2),
          ' 预测 =', np.round(F, 2), ' 残差 =', np.round(y - F, 2),
          ' 误差 =', round(float(((y - F) ** 2).mean()), 3))

print()
print("=" * 64)
print("② 中间档：取平均的个数 M 与方差（理论 1/M）")
print("=" * 64)
r2 = np.random.default_rng(0)
print(f"{'M':>6} {'实测方差':>10} {'理论 1/M':>10} {'实测/理论':>10}")
for M in (1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000):
    v = np.array([r2.normal(0, 1, M).mean() for _ in range(4000)]).var()
    print(f"{M:>6} {v:>10.5f} {1 / M:>10.5f} {v / (1 / M):>10.3f}")

print()
print("=" * 64)
print("③ 等相关且等方差：每项方差 1，共同项标准差 √ρ，独立项标准差 √(1−ρ)")
print("   平均方差 = 1/M + (1 − 1/M)·ρ")
print("=" * 64)


def corr_var(rho, M, trials=3000):
    tot = []
    for _ in range(trials):
        common = r2.normal(0, np.sqrt(rho))
        es = [common + np.sqrt(max(1 - rho, 0)) * r2.normal(0, 1) for _ in range(M)]
        tot.append(np.mean(es))
    return np.var(tot)


print(f"{'ρ':>6} {'M=1':>9} {'M=10':>9} {'M=100':>9} {'M=1000':>9} {'公式 M=1000':>12}")
for rho in (0.0, 0.2, 0.5, 0.8, 0.95):
    row = [corr_var(rho, M) for M in (1, 10, 100, 1000)]
    print(f"{rho:>6} " + " ".join(f"{v:>9.4f}" for v in row)
          + f" {1 / 1000 + (1 - 1 / 1000) * rho:>12.4f}")

print()
print("=" * 64)
print("④ OOB 比例随 n 收敛到 1 − 1/e = 0.3679")
print("=" * 64)
r3 = np.random.default_rng(1)
for n in (5, 10, 20, 50, 100, 1000):
    reps = 2000 if n <= 100 else 300
    cnt = sum(n - len(set(r3.integers(0, n, n).tolist())) for _ in range(reps))
    print(f"  n={n:>5}: 平均袋外 {cnt / reps:>7.2f} 个 比例 {(cnt / reps) / n:.4f}  "
          f"公式 (1−1/n)^n = {(1 - 1 / n) ** n:.4f}")

print()
print("=" * 64)
print("⑤ 抖动对照：换 30 批训练子集，预测标准差与集成准确率")
print("=" * 64)
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

rs = np.random.default_rng(0)
Xall = rs.uniform(0, 1, (600, 6))
yall = (Xall[:, 0] + Xall[:, 1] > 1).astype(int)
probe = rs.uniform(0, 1, (200, 6))
proby = (probe[:, 0] + probe[:, 1] > 1).astype(int)


def trial(fit, n_sub):
    ps = []
    for s in range(30):
        g = np.random.default_rng(100 + s)
        sel = g.choice(600, n_sub, replace=False)
        ps.append(fit(Xall[sel], yall[sel]).predict_proba(probe)[:, 1])
    ps = np.array(ps)
    return ps.mean(0), ps.std(0)


for name, fit in (("单棵深树", lambda a, b: DecisionTreeClassifier(random_state=0).fit(a, b)),
                  ("随机森林300", lambda a, b: RandomForestClassifier(n_estimators=300,
                                                                     random_state=0).fit(a, b)),
                  ("GBDT 200×浅", lambda a, b: GradientBoostingClassifier(n_estimators=200,
                                                                          max_depth=2,
                                                                          random_state=0).fit(a, b))):
    for n_sub in (60, 600):
        mu, sd = trial(fit, n_sub)
        print(f"  {name:<12} 子集 {n_sub:>3} 条：平均抖动 sd={sd.mean():.4f}  "
              f"取均值后判对率={np.mean((mu >= 0.5) == proby):.4f}")

print()
print("=" * 64)
print("⑥ 偏差地板：直线拟合 y = x²，投票救不了")
print("=" * 64)
xs = np.linspace(-3, 3, 60)
ys = xs ** 2
res = ys - np.polyval(np.polyfit(xs, ys, 1), xs)
res2 = ys - np.polyval(np.polyfit(xs, ys, 2), xs)
print(f"  一次拟合残差²均值 = {float((res ** 2).mean()):.3f}   二次拟合 = {float((res2 ** 2).mean()):.3e}")
preds = [np.polyval(np.polyfit(xs + np.random.default_rng(k).normal(0, .05, 60),
                               ys + np.random.default_rng(k).normal(0, .3, 60), 1), xs)
         for k in range(200)]
ens = np.mean(preds, axis=0)
print(f"  单条一次拟合的抖动 sd = {np.std(np.array(preds) - ens, axis=0).mean():.4f}")
print(f"  200 条投票后的抖动 sd = {(np.array(preds) - ens).std(0).mean() / np.sqrt(200):.4f}（理论再除 √200）")
print(f"  但投票后的残差²均值 = {float(((ys - ens) ** 2).mean()):.3f} —— 和单条的偏差地板一个量级，降不掉")
