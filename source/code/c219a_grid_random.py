# 2.19-A 网格搜索 vs 随机搜索：同样的预算，钱花在哪
# 口径：真实数据（sklearn 自带 breast_cancer，569×30）+ 真实 5 折交叉验证。
# 决策树模型小、跑得快，适合把"预算怎么被花掉"这件事看清楚。
import time
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier

SPACE = {                       # 4 个超参，每个 4 个取值 → 全网格 4^4 = 256 个点
    "max_depth": [3, 5, 10, None],
    "min_samples_split": [2, 8, 16, 32],
    "min_samples_leaf": [1, 4, 8, 16],
    "max_features": [2, 5, 15, 30],
}
keys = list(SPACE)
grid = [dict(zip(keys, combo)) for combo in
        [(d, s, l, f) for d in SPACE["max_depth"]
                   for s in SPACE["min_samples_split"]
                   for l in SPACE["min_samples_leaf"]
                   for f in SPACE["max_features"]]]

X, y = load_breast_cancer(return_X_y=True)
folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(X, y))
BUDGET = 24                     # 两种搜索都只许评估 24 个配置


def score(cfg):
    accs = []
    for tr, te in folds:
        m = DecisionTreeClassifier(**cfg, random_state=0)
        m.fit(X[tr], y[tr])
        accs.append(m.score(X[te], y[te]))
    return float(np.mean(accs))


cache = {}                      # 同一个配置只算一次（两种搜索都可能撞上）


def eval_cfg(cfg):
    k = tuple(str(cfg[k]) for k in keys)
    if k not in cache:
        cache[k] = score(cfg)
    return cache[k]


t0 = time.perf_counter()
print(f"全网格 {len(grid)} 个配置｜本次预算 {BUDGET} 次评估")
print("\n── ① 组合爆炸示意：每个超参取 5 个值，增加一维乘 5 倍（另例，非上面的 4 值网格）──")
for d in range(1, 7):
    print(f"  {d} 个超参 × 每个 5 个取值 = 5^{d} = {5 ** d} 次评估")

print("\n── ② 网格取前 24 个：每个维度实际覆盖到几个值 ──")
gcfg = grid[:BUDGET]
for k in keys:
    vals = sorted({str(c[k]) for c in gcfg})
    print(f"  {k:18s} 覆盖 {len(vals)}/{len(SPACE[k])} 个值：{vals}")

print("\n── ③ 随机取 24 个：同样的预算，覆盖面完全不同 ──")
rng = np.random.default_rng(7)
ridx = rng.choice(len(grid), size=BUDGET, replace=False)
rcfg = [grid[i] for i in ridx]
for k in keys:
    vals = sorted({str(c[k]) for c in rcfg})
    print(f"  {k:18s} 覆盖 {len(vals)}/{len(SPACE[k])} 个值：{vals}")

print("\n── ④ 各评 24 次，看最好的那个落在哪（重复 20 轮，每轮换随机种子）──")
gb = max(eval_cfg(c) for c in gcfg)          # 网格是确定性的，20 轮同值
print(f"  网格（1 种，固定前 24 个）          最好 CV 准确率 = {gb:.4f}")
rbest = []
for rep in range(20):
    r = np.random.default_rng(100 + rep)
    idx = r.choice(len(grid), size=BUDGET, replace=False)
    rbest.append(max(eval_cfg(grid[i]) for i in idx))
rb = np.array(rbest)
print(f"  随机 20 轮：最好值 均值 {rb.mean():.4f}｜中位 {np.median(rb):.4f}｜"
      f"最低 {rb.min():.4f}｜最高 {rb.max():.4f}")
print(f"  随机赢过网格的轮数：{(rb > gb).sum()}/20")

print("\n── ⑤ 花全预算把 256 个跑完，看网格内最优是多少 ──")
allsc = [eval_cfg(c) for c in grid]
best = grid[int(np.argmax(allsc))]
print(f"  256 个全评完：网格内最好 {max(allsc):.4f}，配置 = {best}")
print(f"  全部配置的分差范围：{min(allsc):.4f} ~ {max(allsc):.4f}")
print(f"  本次实际评估过的不同配置数：{len(cache)}｜耗时 {time.perf_counter() - t0:.1f}s")
