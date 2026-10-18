# -*- coding: utf-8 -*-
"""2.4 核实：熵/Gini 对照表、10 样本那份数据的信息增益、连续特征阈值扫描、sklearn 对账。"""
import numpy as np

data = [("晴", 0, 0), ("晴", 1, 1), ("阴", 0, 1), ("阴", 1, 1), ("雨", 0, 0),
        ("雨", 1, 0), ("晴", 0, 0), ("阴", 1, 1), ("雨", 0, 1), ("晴", 1, 1)]
labels = np.array([d[2] for d in data])


def entropy(y):
    p = np.mean(y)
    if p in (0, 1):
        return 0.0
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def gini(y):
    p = np.mean(y)
    return 1 - (p * p + (1 - p) * (1 - p))


def info_gain(feature_idx):
    H = entropy(labels)
    rem = 0.0
    for v in {d[feature_idx] for d in data}:
        sub = labels[[d[feature_idx] == v for d in data]]
        rem += len(sub) / len(labels) * entropy(sub)
    return H - rem


print("== 正文代码块的真实输出 ==")
print(f"总熵={entropy(labels):.3f}")
print(f"按天气切的信息增益={info_gain(0):.3f}")
print(f"按周末切的信息增益={info_gain(1):.3f}")

print("\n== 中间档：占比 p = 玩 的占比，从 0/10 到 10/10 ==")
for k in range(0, 11):
    y = np.array([1] * k + [0] * (10 - k))
    print(f"  {k:>2} 玩 {10 - k:>2} 不玩  p={k / 10:.1f}  H={entropy(y):.4f}  Gini={gini(y):.4f}")

print("\n== 换个数走一遍用：12 玩 4 不玩 / 7 玩 3 不玩 / 9 玩 1 不玩 ==")
for k, n in ((7, 10), (9, 10), (12, 16), (6, 10)):
    y = np.array([1] * k + [0] * (n - k))
    print(f"  {k} 玩 {n - k} 不玩 (n={n}): H={entropy(y):.4f}  Gini={gini(y):.4f}")

print("\n== 逐支摊开：按天气切的三支、按周末切的两支 ==")
for feat, name in ((0, "天气"), (1, "周末")):
    H = entropy(labels)
    rem = 0.0
    for v in sorted({d[feat] for d in data}):
        idx = [i for i, d in enumerate(data) if d[feat] == v]
        sub = labels[idx]
        w = len(sub) / len(labels)
        rem += w * entropy(sub)
        print(f"  按{name}切 → {v}: {len(sub)} 条, 玩 {int(sub.sum())}, H={entropy(sub):.4f}, 权重{w:.1f}")
    print(f"  加权熵={rem:.4f}  增益={H - rem:.4f}")

print("\n== 基尼版：用 Gini 选，会不会选出同一棵树 ==")
for feat, name in ((0, "天气"), (1, "周末")):
    G = gini(labels)
    rem = sum(len(labels[[d[feat] == v for d in data]]) / len(labels)
              * gini(labels[[d[feat] == v for d in data]])
              for v in {d[feat] for d in data})
    print(f"  按{name}切：父基尼={G:.4f} 加权子基尼={rem:.4f} 减少={G - rem:.4f}")

print("\n== 连续特征阈值扫描（钱包金额） ==")
wallet = np.array([10, 12, 15, 15, 20, 22, 25, 28, 30, 35], dtype=float)
wl = np.array([0, 0, 0, 1, 1, 0, 1, 1, 1, 1])
H0 = entropy(wl)
print(f"  切分前熵={H0:.4f}")
cands = (wallet[:-1] + wallet[1:]) / 2
for thr in cands:
    left, right = wl[wallet <= thr], wl[wallet > thr]
    if len(left) == 0 or len(right) == 0:
        continue
    rem = len(left) / 10 * entropy(left) + len(right) / 10 * entropy(right)
    print(f"  阈值 {thr:>5.1f}: 左{len(left)}条 H={entropy(left):.4f} | 右{len(right)}条 H={entropy(right):.4f}"
          f" | 加权={rem:.4f} 增益={H0 - rem:.4f}")

print("\n== 和 sklearn 对账 ==")
try:
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.tree import _tree
    X = [[0 if d[0] == "晴" else 1 if d[0] == "阴" else 2, d[1]] for d in data]
    clf = DecisionTreeClassifier(criterion="entropy", random_state=0).fit(X, labels)
    print(f"  sklearn 熵版树 feature 划分: {clf.tree_.feature}, threshold={clf.tree_.threshold}")
    print(f"  深度={clf.get_depth()} 叶子数={clf.get_n_leaves()}")
    print(f"  预测 (晴,周末)=? {[ (0,1) ]} → {clf.predict([[0, 1]])}")
    g = DecisionTreeClassifier(criterion="gini", random_state=0).fit(X, labels)
    print(f"  sklearn 基尼版树 feature 划分: {g.tree_.feature}")
    print(f"  基尼版深度={g.get_depth()} 叶子数={g.get_n_leaves()}")
except Exception as e:
    print("  sklearn 不可用:", e)

print("\n== 贪心的代价：同一份数据，全局最优 vs 贪心 ==")
print(f"  贪心先切天气(增益 {info_gain(0):.4f}) 再切周末；"
      f"先切周末(增益 {info_gain(1):.4f}) 再切天气")
H = entropy(labels)


def gain_after(feat_list):
    """按给定顺序递归切，返回叶子的加权熵"""
    idxs = list(range(len(data)))

    def rec(idxs, feats):
        y = labels[idxs]
        if not feats or entropy(y) == 0 or len(y) <= 1:
            return len(idxs) / len(labels) * entropy(y)
        f = feats[0]
        tot = 0.0
        for v in sorted({data[i][f] for i in idxs}):
            sub = [i for i in idxs if data[i][f] == v]
            tot += rec(sub, feats[1:])
        return tot
    return rec(idxs, feat_list)


for order in ([0, 1], [1, 0]):
    we = gain_after(order)
    print(f"  顺序{order}: 叶子加权熵={we:.4f} 总增益={H - we:.4f}")
