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
