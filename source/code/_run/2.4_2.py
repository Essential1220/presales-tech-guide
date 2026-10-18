def entropy(y):
    p = np.mean(y)                       # 正类占比
    if p in (0, 1): return 0.0           # 全是一类 → 不确定性为 0
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
