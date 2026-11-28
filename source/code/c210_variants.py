# -*- coding: utf-8 -*-
"""2.10 核实：正文两段代码真实输出 + sklearn KFold/StratifiedKFold/TimeSeriesSplit 对账 +
预处理顺序泄漏的量化对照 + 分层重复多次的分布。"""
import numpy as np

print("=" * 60)
print("① 正文第一段真实输出")
print("=" * 60)
rng = np.random.default_rng(42)
idx = np.arange(10)
for k in range(5):
    val = idx[k * 2: k * 2 + 2]
    train = np.concatenate([idx[:k * 2], idx[k * 2 + 2:]])
    print('第', k + 1, '折 验证 =', val.tolist(), ' 训练 =', train.tolist())

labels = np.array([1] * 4 + [0] * 16)
perm = rng.permutation(20)
rand_folds = np.array_split(perm, 5)
print('随机切分后每折正例数 =', [int(labels[f].sum()) for f in rand_folds])
pos = np.array_split(np.arange(4), 5)
neg = np.array_split(np.arange(4, 20), 5)
strat_folds = [np.concatenate([p, n]) for p, n in zip(pos, neg)]
print('分层切分后每折正例数 =', [int(labels[f].sum()) for f in strat_folds])

months = np.arange(1, 13)
perm2 = rng.permutation(12)
rand_train = sorted((perm2[:8] + 1).tolist())
rand_test = sorted((perm2[8:] + 1).tolist())
print('随机切分：训练月 =', rand_train, ' 测试月 =', rand_test)
print('按时间切分：训练月 =', months[:8].tolist(), ' 测试月 =', months[8:].tolist())

print("\n== 随机切分重复 10 次，看每折正例数有多歪 ==")
bad = 0
for s in range(10):
    g = np.random.default_rng(s)
    lf = np.array_split(g.permutation(20), 5)
    cnt = [int(labels[f].sum()) for f in lf]
    if 0 in cnt:
        bad += 1
    print(f"  seed={s}: {cnt}" + ("   ← 有折挂零" if 0 in cnt else ""))
print(f"  10 次里有 {bad} 次出现「某折 0 个正例」")

print("=" * 60)
print("② 正文第二段（诊断欠/过拟合）真实输出")
print("=" * 60)
np.random.seed(0)
n = 500
X = np.column_stack([np.random.uniform(0, 10, n), np.ones(n)])
y = 2.5 * X[:, 0] + 3 + np.random.randn(n) * 1.5
folds = np.array_split(np.random.permutation(n), 5)
tr_rmse, te_rmse = [], []
for k in range(5):
    te_idx = folds[k]
    tr_idx = np.concatenate([folds[i] for i in range(5) if i != k])
    w, *_ = np.linalg.lstsq(X[tr_idx], y[tr_idx], rcond=None)
    tr_rmse.append(float(np.sqrt(np.mean((X[tr_idx] @ w - y[tr_idx]) ** 2))))
    te_rmse.append(float(np.sqrt(np.mean((X[te_idx] @ w - y[te_idx]) ** 2))))
print(f"训练 RMSE 均值 {np.mean(tr_rmse):.4f} | 测试 RMSE 均值 {np.mean(te_rmse):.4f} | "
      f"差距 {np.mean(te_rmse) - np.mean(tr_rmse):+.4f}")
print(f"各折测试 RMSE: {[round(v, 3) for v in te_rmse]}")
print(f"测试 RMSE std/mean = {np.std(te_rmse) / np.mean(te_rmse) * 100:.1f}%")

print("\n== 换成 20 次项的多项式（同一份数据），看差距怎么炸 ==")
for deg in (1, 3, 8, 15, 20):
    Xp = np.vander(X[:, 0] / 10, deg + 1)
    tr, te = [], []
    for k in range(5):
        te_idx = folds[k]
        tr_idx = np.concatenate([folds[i] for i in range(5) if i != k])
        w, *_ = np.linalg.lstsq(Xp[tr_idx], y[tr_idx], rcond=None)
        tr.append(np.sqrt(np.mean((Xp[tr_idx] @ w - y[tr_idx]) ** 2)))
        te.append(np.sqrt(np.mean((Xp[te_idx] @ w - y[te_idx]) ** 2)))
    print(f"  次数 {deg:>2}：训练 RMSE={np.mean(tr):8.4f} 测试 RMSE={np.mean(te):10.4f} "
          f"差距={np.mean(te) - np.mean(tr):+9.4f}")

print("=" * 60)
print("③ 和 sklearn 对账")
print("=" * 60)
from sklearn.model_selection import KFold, StratifiedKFold, TimeSeriesSplit, cross_validate, train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

kf = KFold(n_splits=5)
print("  KFold 5 折（10 个样本）：", [(list(a), list(b)) for a, b in kf.split(np.arange(10))][:1], "…")
for tr, va in kf.split(np.arange(10)):
    print(f"    验证 = {va.tolist()}  训练 = {tr.tolist()}")

y20 = np.array([1] * 4 + [0] * 16)
sk_rand = [int(y20[va].sum()) for _, va in KFold(5).split(y20)]
sk_str = [int(y20[va].sum()) for _, va in StratifiedKFold(5).split(np.zeros(20), y20)]
print(f"  sklearn KFold 每折正例（顺序切，不打乱）= {sk_rand}")
print(f"  sklearn StratifiedKFold 每折正例 = {sk_str}")
print("  4 个正例分到 5 折，总有一折没有正例；分层不能补出更多独立正例。")
g = np.random.default_rng(0)
wr = []
for s in range(200):
    gg = np.random.default_rng(s)
    lfs = np.array_split(gg.permutation(20), 5)
    wr.append([int(y20[f].sum()) for f in lfs])
zero = sum(1 for w in wr if 0 in w)
print(f"  200 次随机切：{zero} 次出现某折 0 正例（{zero / 200 * 100:.0f}%）")

tss = TimeSeriesSplit(n_splits=4)
print("  TimeSeriesSplit 4 段：")
for tr, va in tss.split(np.arange(12)):
    print(f"    训练 = {(tr + 1).tolist()}  验证 = {(va + 1).tolist()}")

print("\n== cross_validate 一行拿训练/测试两套分 ==")
lr = LinearRegression()
cv_splits = [(np.concatenate([folds[i] for i in range(5) if i != k]), folds[k]) for k in range(5)]
sc = cross_validate(lr, X, y, cv=cv_splits, scoring='neg_mean_squared_error', return_train_score=True)
tr_r = np.sqrt(-sc['train_score'])
te_r = np.sqrt(-sc['test_score'])
print(f"  线性回归：训练 RMSE={tr_r.mean():.4f} 测试 RMSE={te_r.mean():.4f} "
      f"std/mean={te_r.std() / te_r.mean() * 100:.1f}%（和手写段对上）")
dt = DecisionTreeClassifier(max_depth=None, random_state=0)
sc2 = cross_validate(dt, X[:, :1], (y > np.median(y)).astype(int), cv=5,
                     scoring='accuracy', return_train_score=True)
print(f"  不限深决策树：训练 acc={sc2['train_score'].mean():.4f} 测试 acc={sc2['test_score'].mean():.4f} "
      f"差距={sc2['train_score'].mean() - sc2['test_score'].mean():+.4f} ← 过拟合的样子")

print("\n== 预处理顺序泄漏：先标准化全部再切 vs 先切再只在训练集 fit ==")
rs = np.random.default_rng(0)
nn = 400
Xl = rs.normal(0, 1, (nn, 3))
yl = (Xl[:, 0] * 2 + rs.normal(0, 1, nn) > 0.6).astype(int)
Xl[:20] += 4.0
yl[:20] = 1
Xtr, Xte, ytr, yte = train_test_split(Xl, yl, test_size=120, random_state=0, stratify=yl)


def score(use_leaky):
    if use_leaky:
        from sklearn.preprocessing import StandardScaler as SS
        s = SS().fit(Xl)
        Xt, Xe = s.transform(Xtr), s.transform(Xte)
        m = LinearRegression().fit(Xt, ytr)
        return m.score(Xe, yte)
    p = make_pipeline(StandardScaler(), LinearRegression())
    p.fit(Xtr, ytr)
    return p.score(Xte, yte)


print(f"  全量 fit（泄漏）测试 R² = {score(True):.4f}")
print(f"  训练侧 fit（Pipeline）测试 R² = {score(False):.4f}")
print("  同一测试变换下，线性回归加截距时，正仿射缩放不改变预测；本例分数相同不代表泄漏无害。")

# 特征筛选泄漏
from sklearn.feature_selection import SelectKBest
f_sel_leak = SelectKBest(k=2).fit(Xl, yl)
from sklearn.metrics import r2_score
p2 = make_pipeline(StandardScaler(), SelectKBest(k=2), LinearRegression())
p2.fit(Xtr, ytr)
m_leak = LinearRegression().fit(f_sel_leak.transform(Xtr), ytr)
print(f"  用全体数据挑特征再训练：测试 R² = {m_leak.score(f_sel_leak.transform(Xte), yte):.4f}")
pred = p2.predict(Xte)
print(f"  锁进 Pipeline 后：测试 R² = {r2_score(yte, pred):.4f}")
print("  本例全局与折内筛选碰巧选中同一列，所以得分相同；不能把同分当作泄漏可接受。")
