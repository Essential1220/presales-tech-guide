def fit_stump(target):
    """弱学习器：在相邻样本中点里找一刀，让两叶残差平方和最小"""
    best = None
    for i in range(len(x) - 1):
        th = (x[i] + x[i + 1]) / 2          # 候选切分点
        l, r = target[x < th], target[x >= th]
        sse = ((l - l.mean()) ** 2).sum() + ((r - r.mean()) ** 2).sum()
        if best is None or sse < best[0]:
            best = (sse, th, l.mean(), r.mean())
    return best                              # (误差, 切分点, 左叶值, 右叶值)
