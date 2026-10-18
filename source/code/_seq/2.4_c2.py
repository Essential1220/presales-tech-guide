data = [("晴", 0, 0), ("晴", 1, 1), ("阴", 0, 1), ("阴", 1, 1), ("雨", 0, 0),
        ("雨", 1, 0), ("晴", 0, 0), ("阴", 1, 1), ("雨", 0, 1), ("晴", 1, 1)]
labels = np.array([d[2] for d in data])


def entropy(y):
    p = np.mean(y)                       # 正类占比
    if p in (0, 1): return 0.0           # 全是一类 → 不确定性为 0
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
