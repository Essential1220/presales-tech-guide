score = np.concatenate([rng.normal(1.5, 1, 10), rng.normal(0, 1, 990)])  # 正例分总体更高

def roc_auc(y, s):                       # 秩和公式：正例得分排在负例前面的概率
    order = np.argsort(s)
    rank = np.empty(len(s), int)
    rank[order] = np.arange(1, len(s) + 1)
    n_pos, n_neg = int(y.sum()), int((y == 0).sum())
    return (rank[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)

def avg_precision(y, s):                 # PR 曲线下面积（近似）
    order = np.argsort(-s)               # 注意是 -s：分数从高到低
    yy = y[order]
    return float(np.mean(np.cumsum(yy)[yy == 1]
                         / (np.arange(1, len(y) + 1)[yy == 1])))

print('ROC-AUC =', round(roc_auc(y, score), 3),
      ' PR 曲线下面积 =', round(avg_precision(y, score), 3))
