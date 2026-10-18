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
