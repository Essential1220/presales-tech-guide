y = np.array([1] * 10 + [0] * 990)

def conf(y, p):
    TP = int(((y == 1) & (p == 1)).sum())
    FP = int(((y == 0) & (p == 1)).sum())
    FN = int(((y == 1) & (p == 0)).sum())
    TN = int(((y == 0) & (p == 0)).sum())
    return TP, FP, FN, TN

def prf(y, p):
    TP, FP, FN, TN = conf(y, p)
    acc = (TP + TN) / len(y)
    prec = TP / (TP + FP) if TP + FP else 0.0
    rec = TP / (TP + FN)
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return acc, prec, rec, f1

pred_a = np.zeros(1000, dtype=int)      # 模型A：全部判负类
pred_b = np.zeros(1000, dtype=int)      # 模型B：抓到 8 条欺诈，误报 20 条
pred_b[:8] = 1                          # 前 8 条正例判对 → TP=8
pred_b[10:30] = 1                       # 第 10~29 条是负例却被喊正 → FP=20
