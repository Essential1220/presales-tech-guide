# 1.6 配套示例：五点 ROC-AUC 与不平衡合成交易的阈值对照
# 口径：五点手算；2000 笔合成交易，正类占 2%，seed=42。
import numpy as np

def pairwise_auc(labels, scores):
    """AUC 只看正负配对；同分记半对，单类别时无定义。"""
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=float)
    if (labels.ndim != 1 or labels.shape != scores.shape
            or not np.isin(labels, [0, 1]).all() or not np.isfinite(scores).all()):
        raise ValueError("需要同形的一维0/1标签和有限分数")
    positive = scores[labels == 1][:, None]
    negative = scores[labels == 0][None, :]
    if not positive.size or not negative.size:
        raise ValueError("AUC需要同时存在正负样本")
    return float(np.mean((positive > negative).astype(float) + .5 * (positive == negative)))


def probability_scores(labels, probabilities):
    """返回平均对数损失和 Brier；错误答案报概率1时，对数损失为无穷。"""
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities, dtype=float)
    if (labels.ndim != 1 or not labels.size or labels.shape != probabilities.shape
            or not np.isin(labels, [0, 1]).all() or not np.isfinite(probabilities).all()
            or np.any((probabilities < 0) | (probabilities > 1))):
        raise ValueError("需要同形的0/1标签和[0,1]内概率")
    true_probability = np.where(labels == 1, probabilities, 1 - probabilities)
    with np.errstate(divide="ignore"):
        log_loss = float(np.mean(-np.log(true_probability)))
    return log_loss, float(np.mean((probabilities - labels) ** 2))


pos = [0.9, 0.6, 0.4]          # 3 个正样本 A、C、D 的得分
neg = [0.7, 0.2]               # 2 个负样本 B、E 的得分
pairs = [(p, n) for p in pos for n in neg]
wins = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p, n in pairs)
auc_pair = wins / len(pairs)
# 不省略任何分数阈值；稀疏抽点的连线通常会改变面积。
pts = [(0.0, 0.0), (0.0, 1/3), (0.5, 1/3),
       (0.5, 2/3), (0.5, 1.0), (1.0, 1.0)]
auc_area = sum((pts[i][1] + pts[i+1][1]) / 2 * (pts[i+1][0] - pts[i][0])
               for i in range(len(pts) - 1))
print("① 配对法 AUC = %.4f   梯形法 AUC = %.4f" % (auc_pair, auc_area))
five_labels = np.array([1, 0, 1, 1, 0])
five_scores = np.array([.9, .7, .6, .4, .2])
for tag, values in (("原始概率", five_scores), ("平方概率", five_scores ** 2)):
    log_loss, brier = probability_scores(five_labels, values)
    print(f"   {tag}：AUC={pairwise_auc(five_labels, values):.4f}，"
          f"LogLoss={log_loss:.3f}，Brier={brier:.3f}")
print(f"   非插值AP={(1 + 2/3 + 3/4)/3:.3f}；梯形PR-AUC={55/72:.3f}")
calibration_labels = np.array([1] * 40 + [0] * 10 + [1] * 10 + [0] * 40)
for tag, values in (("常数0.5（校准但不区分风险）", np.full(100, .5)),
                    ("0.7/0.3（未校准但区分风险）", np.repeat([.7, .3], 50)),
                    ("0.8/0.2（按两组真实比例）", np.repeat([.8, .2], 50))):
    print(f"   {tag}：Brier={probability_scores(calibration_labels, values)[1]:.3f}")

rng = np.random.default_rng(42)
n, k = 2000, 40                                  # 2000 笔合成交易，40 笔正类（2%）
y = np.zeros(n, dtype=int); y[:k] = 1; rng.shuffle(y)
score = np.empty(n)
score[y == 1] = np.clip(rng.normal(0.60, 0.18, k), 0, 1)      # 欺诈样本得分偏高但很散
score[y == 0] = np.clip(rng.normal(0.25, 0.15, n - k), 0, 1)  # 正常交易得分偏低
print("② 合成示例：2000 笔、其中 40 笔为欺诈标签（正类占 2%）")
for th in (0.5, 0.35):
    p = (score >= th).astype(int)
    TP = int(((y == 1) & (p == 1)).sum()); FP = int(((y == 0) & (p == 1)).sum())
    FN = int(((y == 1) & (p == 0)).sum()); TN = int(((y == 0) & (p == 0)).sum())
    acc = (TP + TN) / n
    prec = TP / (TP + FP); rec = TP / (TP + FN)
    f1 = 2 * prec * rec / (prec + rec)
    print("   阈值=%.2f  TP=%2d FP=%3d FN=%2d TN=%4d  acc=%.4f  prec=%.3f  rec=%.3f  f1=%.3f"
          % (th, TP, FP, FN, TN, acc, prec, rec, f1))
print("   全猜正常：acc=%.3f  召回=0.000" % ((y == 0).sum() / n))
try:
    from sklearn.metrics import roc_auc_score
    print("   AUC=%.3f（sklearn，用本节同样的 score）" % roc_auc_score(y, score))
except ImportError:
    positive_scores = score[y == 1][:, None]
    negative_scores = score[y == 0][None, :]
    area = float(np.mean((positive_scores > negative_scores).astype(float)
                         + 0.5 * (positive_scores == negative_scores)))
    print("   AUC=%.3f（正负配对，同分记半对，不依赖 sklearn）" % area)
