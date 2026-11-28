# -*- coding: utf-8 -*-
"""2.14 核实：正文代码真实输出、学习率改动的后果、RF/GBDT 在同一份表格数据上的
方差-偏差实测对照、MDI 偏爱高基数列的复现、树数与深度的收益曲线、外推能力差。"""
import numpy as np

x = np.array([1, 2, 3, 4, 5, 6], dtype=float)
y = np.array([1.1, 1.3, 3.0, 3.2, 5.1, 5.4])


def fit_stump(target, lr_x=x):
    best = None
    for i in range(len(lr_x) - 1):
        th = (lr_x[i] + lr_x[i + 1]) / 2
        l, r = target[lr_x < th], target[lr_x >= th]
        sse = ((l - l.mean()) ** 2).sum() + ((r - r.mean()) ** 2).sum()
        if best is None or sse < best[0]:
            best = (sse, th, l.mean(), r.mean())
    return best


def boost(lr, rounds=5, loss="mse"):
    pred = np.full_like(y, y.mean())
    hist = [float(((y - pred) ** 2).mean())]
    cuts = []
    for _ in range(rounds):
        resid = y - pred
        target = np.sign(resid) if loss == "mae" else resid
        _, th, lv, rv = fit_stump(target)
        pred = pred + lr * np.where(x < th, lv, rv)
        cuts.append(th)
        hist.append(float(((y - pred) ** 2).mean()))
    return hist, cuts, pred


print("== ① 正文代码真实输出（lr=0.5）==")
h, cuts, pred = boost(0.5)
print("初始预测:", round(float(y.mean()), 3), " MSE:", round(h[0], 3))
for i, (c, m) in enumerate(zip(cuts, h[1:]), 1):
    print(f"第{i}轮 切在 x={c}  MSE: {m:.4f}")
print("每轮切点:", cuts)

pred6 = np.array([0.0, 0.0, 2.5, 2.5, 6.0, 6.0])
print("MSE 的负梯度(正比于 y-pred):", np.round(y - pred6, 2))
print("MAE 的负梯度 sign(y-pred):", np.sign(y - pred6))
y01 = np.array([1.0, 0.0, 1.0, 0.0])
p = np.array([0.7, 0.3, 0.4, 0.9])
print("对数损失的负梯度 y-p:", np.round(y01 - p, 2))

print("\n== ② 改哪会坏：学习率与轮数 ==")
for lr in (1.0, 0.5, 0.3, 0.1, 0.05):
    for n in (5, 20, 60, 200):
        h, cuts, _ = boost(lr, n)
        print(f"  lr={lr:<5} 轮数={n:<4} 最终 MSE={h[-1]:.4f}" + (f"（第 {len([m for m in h if m>0.05])} 轮才降到 0.05 以下）" if n >= 60 else ""))
h, cuts, _ = boost(1.0, 5)
print("  lr=1.0 每轮切点:", cuts, " MSE 轨迹:", [round(m, 3) for m in h])
h, cuts, _ = boost(0.5, 5, loss="mae")
print("  用 MAE 目标（sign）时 5 轮 MSE:", [round(m, 3) for m in h], " 切点:", cuts)

print("\n== ③ 同一份表格数据上，RF 与 GBDT 的方差/偏差实测 ==")
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
rs = np.random.default_rng(0)
n, p = 1200, 8
X = rs.normal(0, 1, (n, p))
signal = (X[:, 0] ** 2 - X[:, 1] + np.sin(3 * X[:, 2]))
yreg = signal + rs.normal(0, 0.3, n)
idx = rs.permutation(n)
tr, te = idx[:900], idx[900:]


def trial(make, ns=25):
    ps = []
    for s in range(ns):
        g = np.random.default_rng(100 + s)
        sel = g.choice(tr, 600, replace=False)
        m = make().fit(X[sel], yreg[sel])
        ps.append(m.predict(X[te]))
    ps = np.array(ps)
    return ps.mean(0), ps.std(0), np.mean((ps.mean(0) - signal[te]) ** 2), np.mean(ps.std(0) ** 2)


for nm, make in (("单棵深树", lambda: DecisionTreeRegressor(random_state=0)),
                 ("随机森林 300", lambda: RandomForestRegressor(n_estimators=300, random_state=0)),
                 ("GBDT 300×浅", lambda: GradientBoostingRegressor(n_estimators=300, random_state=0))):
    mu, sd, bias2, var = trial(make)
    mse = np.mean((mu - yreg[te]) ** 2)
    print(f"  {nm:<12} 换 25 批子集：平均抖动 sd={sd.mean():.4f}  均值方案的测试 MSE={mse:.4f}"
          f"  对无噪声条件均值的偏差²={bias2:.4f} 有限 25 批的预测方差={var:.4f}")

print("\n== ④ 袋外比例实测：抽 n 次有放回，进袋多少 ==")
for n_ in (10, 100, 1000):
    cnt = []
    for s in range(2000):
        g = np.random.default_rng(s)
        cnt.append(len(set(g.integers(0, n_, n_))) / n_)
    print(f"  n={n_:>5}: 进袋比例均值={np.mean(cnt):.4f}  袋外={1 - np.mean(cnt):.4f}"
          f"（有限 n 理论 袋外/进袋 {(1 - 1 / n_) ** n_:.4f} / {1 - (1 - 1 / n_) ** n_:.4f}）")

print("\n== ⑤ MDI 偏爱高基数列：加一列'流水号'看排名 ==")
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.datasets import load_iris
iris = load_iris()
Xid = np.column_stack([iris.data, np.arange(iris.data.shape[0]) * 1.0])
names = ["花萼长", "花萼宽", "花瓣长", "花瓣宽", "流水号"]
rf = RandomForestClassifier(n_estimators=300, random_state=0).fit(Xid, iris.target)
mdi = rf.feature_importances_
order = mdi.argsort()[::-1]
print("  MDI 排名:", "  ".join(f"{names[i]}={mdi[i]:.3f}" for i in order))
pi = permutation_importance(rf, Xid, iris.target, n_repeats=20, random_state=0)
po = pi.importances_mean.argsort()[::-1]
print("  Permutation 排名:", "  ".join(f"{names[i]}={pi.importances_mean[i]:.3f}" for i in po))
from sklearn.model_selection import train_test_split
train_idx, test_idx = train_test_split(
    np.arange(iris.data.shape[0]), train_size=80, random_state=0, stratify=iris.target,
)
rf2 = RandomForestClassifier(n_estimators=300, random_state=0).fit(Xid[train_idx], iris.target[train_idx])
print(f"  分层 80 条训练、70 条留出：流水号 MDI={rf2.feature_importances_[4]:.3f}"
      f"，留出准确率={rf2.score(Xid[test_idx], iris.target[test_idx]):.3f}")

print("\n== ⑥ 树模型不会外推：训练集 0~1，问 x=3 ==")
xs = np.linspace(0, 1, 20)
ys = 2 * xs
m = DecisionTreeRegressor().fit(xs.reshape(-1, 1), ys)
mg = GradientBoostingRegressor(n_estimators=100, random_state=0).fit(xs.reshape(-1, 1), ys)
mr = RandomForestRegressor(n_estimators=100, random_state=0).fit(xs.reshape(-1, 1), ys)
print(f"  真值 y=2x：x=3 → 6.0；树桩={float(m.predict([[3]])[0]):.2f} GBDT={float(mg.predict([[3]])[0]):.2f} RF={float(mr.predict([[3]])[0]):.2f}")
from sklearn.linear_model import LinearRegression
print(f"  对照线性回归：x=3 → {float(LinearRegression().fit(xs.reshape(-1,1), ys).predict([[3]])[0]):.2f}")

print("\n== ⑦ 和 sklearn 对账：手写 GBDT vs GradientBoostingRegressor ==")
Xc = x.reshape(-1, 1)
for n in (1, 2, 3, 5):
    g = GradientBoostingRegressor(n_estimators=n, learning_rate=0.5, max_depth=1, random_state=0).fit(Xc, y)
    h, _, _ = boost(0.5, n)
    print(f"  {n} 轮：手写 MSE={h[-1]:.4f}  sklearn MSE={float(np.mean((y - g.predict(Xc)) ** 2)):.4f}")
