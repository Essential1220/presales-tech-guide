# -*- coding: utf-8 -*-
"""2.5 核实：根切分到底在哪一列、缩放后阈值怎么变、深度-准确率曲线、
加噪后训练/测试分离（过拟合）、与 sklearn 对账、6 点手算走一遍。"""
import numpy as np

np.random.seed(0)
n = 400
X = np.random.uniform(0, 1, (n, 2))
y = (X[:, 0] + X[:, 1] > 1.0).astype(int)


def best_split(X, y):
    best = None
    for d in range(X.shape[1]):
        for thr in np.unique(X[:, d])[:-1]:
            left = X[:, d] <= thr
            if left.all() or (~left).all():
                continue
            p1, p2 = y[left].mean(), y[~left].mean()
            imp = left.sum() * (1 - p1 ** 2 - (1 - p1) ** 2) + (~left).sum() * (1 - p2 ** 2 - (1 - p2) ** 2)
            if best is None or imp < best[0]:
                best = (imp, d, thr)
    return best


def build(X, y, depth):
    if depth == 0 or len(set(y.tolist())) == 1:
        return int(y.mean() >= 0.5)
    s = best_split(X, y)
    if s is None:
        return int(y.mean() >= 0.5)
    _, d, thr = s
    left = X[:, d] <= thr
    return ('?', d, thr, build(X[left], y[left], depth - 1), build(X[~left], y[~left], depth - 1))


def predict(tree, x):
    while isinstance(tree, tuple):
        tree = tree[3] if x[tree[1]] <= tree[2] else tree[4]
    return tree


print("== 正文那段代码的真实输出（重跑核对）==")
for depth in (1, 2, 4, 8):
    t = build(X, y, depth)
    acc = np.mean([predict(t, X[i]) == y[i] for i in range(n)])
    print(f"  树深度 {depth}: 训练准确率 {acc:.3f}")
X2 = X.copy()
X2[:, 0] *= 100
X2[:, 1] *= 1000
t1, t2 = build(X, y, 4), build(X2, y, 4)
same = all(predict(t1, X[i]) == predict(t2, X2[i]) for i in range(n))
print(f"  根切分: 原始 特征{t1[1]} 阈值 {t1[2]:.4f} | 缩放后 特征{t2[1]} 阈值 {t2[2]:.2f}")
print(f"  400 个样本预测完全一致: {same}")

print("\n== 两列分别缩放 100、1000 倍；阈值随所切分量纲改变 ==")
print(f"  两列分别放大：x0×100、x1×1000；候选阈值按观测值遍历，"
      f"本例仍先选到第 1 列")
b = best_split(X, y)
print(f"  根切分 = imp={b[0]:.2f} 特征{b[1]} 阈值{b[2]:.4f}")
X3 = X.copy()
X3[:, 1] *= 100          # 缩放“被选中的那一列”
t3 = build(X3, y, 4)
print(f"  两列分别放大后：根切分 特征{t2[1]} 阈值{t2[2]:.2f}（第 1 列×1000）")
same2 = all(predict(t1, X[i]) == predict(t2, X2[i]) for i in range(n))
print(f"  400 个样本预测一致: {same2}")
X3 = X.copy()
X3[:, 1] *= 100          # 单独放大原根切分所在的第 1 列
t3 = build(X3, y, 4)
print(f"  只放大第 1 列 → 根切分 特征{t3[1]} 阈值{t3[2]:.2f}（0.4370×100 = 43.70）")
same3 = all(predict(t1, X[i]) == predict(t3, X3[i]) for i in range(n))
print(f"  400 个样本预测一致: {same3}")
for dsc, tt in (("两列×100/1000", t2), ("仅第1列×100", t3)):
    print(f"  {dsc}：该列阈值/形状 特征{tt[1]} 阈值{tt[2]:.4f}")

print("\n== 中间档：深度 1~10 的训练准确率（干净标签）==")
for depth in range(1, 11):
    t = build(X, y, depth)
    acc = np.mean([predict(t, X[i]) == y[i] for i in range(n)])
    print(f"  depth={depth:>2}  训练={acc:.3f}")

print("\n== 真实规模：加 10% 标签噪声，看训练/测试分道 ==")
rng = np.random.default_rng(0)
Xa = np.random.uniform(0, 1, (1000, 2))
ya = (Xa[:, 0] + Xa[:, 1] > 1.0).astype(int)
flip = rng.random(1000) < 0.10
ya[flip] = 1 - ya[flip]
Xtr, ytr, Xte, yte = Xa[:700], ya[:700], Xa[700:], ya[700:]
for depth in (1, 2, 3, 4, 6, 8, 10):
    t = build(Xtr, ytr, depth)
    atr = np.mean([predict(t, Xtr[i]) == ytr[i] for i in range(len(Xtr))])
    ate = np.mean([predict(t, Xte[i]) == yte[i] for i in range(len(Xte))])
    print(f"  depth={depth:>2}  训练={atr:.3f}  测试={ate:.3f}  差={atr - ate:+.3f}")

print("\n== 和 sklearn 对账 ==")
from sklearn.tree import DecisionTreeClassifier
for depth in (1, 2, 4, 8):
    c = DecisionTreeClassifier(criterion="gini", max_depth=depth, random_state=0).fit(X, y)
    mine = build(X, y, depth)
    acc = np.mean([predict(mine, X[i]) == y[i] for i in range(n)])
    print(f"  depth={depth}: sklearn={c.score(X, y):.3f} 手写={acc:.3f} "
          f"根切分 sklearn={c.tree_.feature[0]}/{c.tree_.threshold[0]:.4f} 手写={t1[1]}/{t1[2]:.4f}")

print("\n== 6 个点手算走一遍 best_split ==")
Xs = np.array([[0.1], [0.3], [0.4], [0.7], [0.8], [0.9]])
ys = np.array([0, 0, 1, 0, 1, 1])
p0 = ys.mean()                       # 3 个正例 / 6 个样本 = 0.5
H0 = 1 - p0 ** 2 - (1 - p0) ** 2
print(f"  父：6 个点，3 个 0、3 个 1；Gini={H0:.4f}")
values = np.unique(Xs[:, 0])
thresholds = (values[:-1] + values[1:]) / 2
for thr in thresholds:
    left = Xs[:, 0] <= thr
    p1, p2 = ys[left].mean(), ys[~left].mean()
    g1 = 1 - p1 ** 2 - (1 - p1) ** 2
    g2 = 1 - p2 ** 2 - (1 - p2) ** 2
    imp = left.sum() * g1 + (~left).sum() * g2
    print(f"  阈值 {thr:.2f}: 左{left.sum()}个 p1={p1:.3f} Gini1={g1:.4f} | "
          f"右{(~left).sum()}个 p2={p2:.3f} Gini2={g2:.4f} | 加权不纯度={imp:.4f}")
