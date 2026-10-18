# 1.7 的两个数：①AUC 用配对数和用梯形面积是不是同一个数 ②真实规模、极不平衡时准确率还剩多少真话
# 口径：①用本节正文那 5 个样本，不引外部数据；②合成 2000 单、2% 欺诈，seed=42
import numpy as np

pos = [0.9, 0.6, 0.4]          # 3 个正样本 A、C、D 的得分
neg = [0.7, 0.2]               # 2 个负样本 B、E 的得分
pairs = [(p, n) for p in pos for n in neg]
wins = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p, n in pairs)
auc_pair = wins / len(pairs)
# 阈值从 0.8 / 0.5 / 0.1 扫出来的三个 ROC 点，按 FPR 从小到大排
pts = [(0.0, 0.0), (0.0, 1/3), (0.5, 2/3), (1.0, 1.0)]
auc_area = sum((pts[i][1] + pts[i+1][1]) / 2 * (pts[i+1][0] - pts[i][0])
               for i in range(len(pts) - 1))
print("① 配对法 AUC = %.4f   梯形法 AUC = %.4f" % (auc_pair, auc_area))

rng = np.random.default_rng(42)
n, k = 2000, 40                                  # 2000 笔交易，40 笔真欺诈（2%）
y = np.zeros(n, dtype=int); y[:k] = 1; rng.shuffle(y)
score = np.empty(n)
score[y == 1] = np.clip(rng.normal(0.60, 0.18, k), 0, 1)      # 欺诈样本得分偏高但很散
score[y == 0] = np.clip(rng.normal(0.25, 0.15, n - k), 0, 1)  # 正常交易得分偏低
print("② 真实规模：2000 笔、其中 40 笔欺诈（正类占 2%）")
for th in (0.5, 0.35):
    p = (score >= th).astype(int)
    TP = int(((y == 1) & (p == 1)).sum()); FP = int(((y == 0) & (p == 1)).sum())
    FN = int(((y == 1) & (p == 0)).sum()); TN = int(((y == 0) & (p == 0)).sum())
    acc = (TP + TN) / n
    prec = TP / (TP + FP); rec = TP / (TP + FN)
    f1 = 2 * prec * rec / (prec + rec)
    print("   阈值=%.2f  TP=%2d FP=%3d FN=%2d TN=%4d  acc=%.3f  prec=%.3f  rec=%.3f  f1=%.3f"
          % (th, TP, FP, FN, TN, acc, prec, rec, f1))
print("   全猜正常：acc=%.3f  召回=0.000" % ((y == 0).sum() / n))
try:
    from sklearn.metrics import roc_auc_score
    print("   AUC=%.3f（sklearn，用本节同样的 score）" % roc_auc_score(y, score))
except ImportError:
    order = np.argsort(-score)                    # 没装 sklearn 就自己按配对数算
    ranked = y[order]
    rank_pts = [(0.0, 0.0)]
    for i in range(n):
        tp = int((ranked[:i+1] == 1).sum()); fp = i + 1 - tp
        rank_pts.append((fp / int((y == 0).sum()), tp / k))
    area = sum((rank_pts[i][1] + rank_pts[i+1][1]) / 2 * (rank_pts[i+1][0] - rank_pts[i][0])
               for i in range(len(rank_pts) - 1))
    print("   AUC=%.3f（手写梯形面积，不依赖 sklearn）" % area)
