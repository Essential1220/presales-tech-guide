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


for th in (1.5, 0.9, 0.5):
    p = (score >= th).astype(int)
    acc, prec, rec, f1 = prf(y, p)
    print(f'阈值={th} 预测为正={int(p.sum())} 条',
          f'准确率={acc:.3f} 精确率={prec:.3f} 召回率={rec:.3f} F1={f1:.3f}')


# 代码验证：不平衡数据下准确率的欺骗性、精确率/召回率/F1、ROC 与 PR 的差别
import numpy as np

rng = np.random.default_rng(7)

# ---- 1) 1000 条样本，只有 10 条正例（欺诈），两个模型各判一遍 ----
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
pred_b[:8] = 1
pred_b[10:30] = 1

for name, p in (('A 全判负类', pred_a), ('B 抓 8 误报 20', pred_b)):
    TP, FP, FN, TN = conf(y, p)
    acc, prec, rec, f1 = prf(y, p)
    print(name, f'TP={TP} FP={FP} FN={FN} TN={TN}',
          f'准确率={acc:.3f} 精确率={prec:.3f} 召回率={rec:.3f} F1={f1:.3f}')

# ---- 2) 一个“看起来很准”的打分模型：ROC-AUC 与 PR 曲线下面积的差别 ----
score = np.concatenate([rng.normal(1.5, 1, 10), rng.normal(0, 1, 990)])  # 正例分总体更高

def roc_auc(y, s):                       # 秩和公式：正例得分排在负例前面的概率
    order = np.argsort(s)
    rank = np.empty(len(s), int)
    rank[order] = np.arange(1, len(s) + 1)
    n_pos, n_neg = int(y.sum()), int((y == 0).sum())
    return (rank[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)

def avg_precision(y, s):                 # PR 曲线下面积（近似）
    order = np.argsort(-s)
    yy = y[order]
    return float(np.mean(np.cumsum(yy)[yy == 1]
                         / (np.arange(1, len(y) + 1)[yy == 1])))

print('ROC-AUC =', round(roc_auc(y, score), 3),
      ' PR 曲线下面积 =', round(avg_precision(y, score), 3))

# ---- 3) 阈值移动：同一个模型，换阈值就换了“抓多少、冤枉多少” ----
for th in (1.5, 0.9, 0.5):
    p = (score >= th).astype(int)
    acc, prec, rec, f1 = prf(y, p)
    print(f'阈值={th} 预测为正={int(p.sum())} 条',
          f'准确率={acc:.3f} 精确率={prec:.3f} 召回率={rec:.3f} F1={f1:.3f}')
