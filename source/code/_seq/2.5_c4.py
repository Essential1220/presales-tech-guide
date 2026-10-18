np.random.seed(0)
n = 400
X = np.random.uniform(0, 1, (n, 2))
y = (X[:, 0] + X[:, 1] > 1.0).astype(int)      # 斜线边界：x1 + x2 > 1


def best_split(X, y):                           # 贪心选基尼不纯度下降最多的切分
    best = None
    for d in range(X.shape[1]):
        for thr in np.unique(X[:, d])[:-1]:
            left = X[:, d] <= thr
            if left.all() or (~left).all():     # 这一刀没分成两半，白切
                continue
            p1, p2 = y[left].mean(), y[~left].mean()
            imp = left.sum() * (1 - p1**2 - (1-p1)**2) + (~left).sum() * (1 - p2**2 - (1-p2)**2)
            if best is None or imp < best[0]:
                best = (imp, d, thr)
    return best


def build(X, y, depth):                          # 递归建树
    if depth == 0 or len(set(y.tolist())) == 1:
        return int(y.mean() >= 0.5)
    s = best_split(X, y)
    if s is None:
        return int(y.mean() >= 0.5)
    _, d, thr = s
    left = X[:, d] <= thr
    return ('?', d, thr, build(X[left], y[left], depth-1), build(X[~left], y[~left], depth-1))

def predict(tree, x):                            # 预测只走一条路径
    while isinstance(tree, tuple):
        tree = tree[3] if x[tree[1]] <= tree[2] else tree[4]
    return tree


import numpy as np
np.random.seed(0)
n = 400
X = np.random.uniform(0, 1, (n, 2))
y = (X[:, 0] + X[:, 1] > 1.0).astype(int)      # 斜线边界：x1 + x2 > 1

def best_split(X, y):                           # 贪心选基尼不纯度下降最多的切分
    best = None
    for d in range(X.shape[1]):
        for thr in np.unique(X[:, d])[:-1]:
            left = X[:, d] <= thr
            if left.all() or (~left).all():
                continue
            p1, p2 = y[left].mean(), y[~left].mean()
            imp = left.sum() * (1 - p1**2 - (1-p1)**2) + (~left).sum() * (1 - p2**2 - (1-p2)**2)
            if best is None or imp < best[0]:
                best = (imp, d, thr)
    return best

def build(X, y, depth):                          # 递归建树
    if depth == 0 or len(set(y.tolist())) == 1:
        return int(y.mean() >= 0.5)
    s = best_split(X, y)
    if s is None:
        return int(y.mean() >= 0.5)
    _, d, thr = s
    left = X[:, d] <= thr
    return ('?', d, thr, build(X[left], y[left], depth-1), build(X[~left], y[~left], depth-1))

def predict(tree, x):                            # 预测只走一条路径
    while isinstance(tree, tuple):
        tree = tree[3] if x[tree[1]] <= tree[2] else tree[4]
    return tree

print("实证一：斜线边界靠层数堆（轴平行的小台阶逼近斜线）")
for depth in (1, 2, 4, 8):
    tree = build(X, y, depth)
    acc = np.mean([predict(tree, X[i]) == y[i] for i in range(n)])
    print(f"  树深度 {depth}: 训练准确率 {acc:.3f}")

print("实证二：免标准化（两列分别放大 100 倍和 1000 倍）")
X2 = X.copy(); X2[:, 0] *= 100; X2[:, 1] *= 1000
t1, t2 = build(X, y, 4), build(X2, y, 4)
same = all(predict(t1, X[i]) == predict(t2, X2[i]) for i in range(n))
print(f"  根切分: 原始 特征{t1[1]} 阈值 {t1[2]:.4f} | 缩放后 特征{t2[1]} 阈值 {t2[2]:.2f}")
print(f"  400 个样本预测完全一致: {same}")
