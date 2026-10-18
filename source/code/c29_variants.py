# -*- coding: utf-8 -*-
"""2.9 核实：正文代码真实输出、与 sklearn 对账、阈值扫描全表、
class weight 是否真能把召回拉起来、SMOTE/过采样与欠采样的效果对照。"""
import numpy as np

rng = np.random.default_rng(7)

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


print("== ① 正文第一段真实输出 ==")
pred_a = np.zeros(1000, dtype=int)
pred_b = np.zeros(1000, dtype=int)
pred_b[:8] = 1
pred_b[10:30] = 1
for name, p in (('A 全判负类', pred_a), ('B 抓 8 误报 20', pred_b)):
    TP, FP, FN, TN = conf(y, p)
    acc, prec, rec, f1 = prf(y, p)
    print(name, f'TP={TP} FP={FP} FN={FN} TN={TN}',
          f'准确率={acc:.3f} 精确率={prec:.3f} 召回率={rec:.3f} F1={f1:.3f}')

score = np.concatenate([rng.normal(1.5, 1, 10), rng.normal(0, 1, 990)])


def roc_auc(y, s):
    order = np.argsort(s)
    rank = np.empty(len(s), int)
    rank[order] = np.arange(1, len(s) + 1)
    n_pos, n_neg = int(y.sum()), int((y == 0).sum())
    return (rank[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def avg_precision(y, s):
    order = np.argsort(-s)
    yy = y[order]
    return float(np.mean(np.cumsum(yy)[yy == 1]
                         / (np.arange(1, len(y) + 1)[yy == 1])))


print("\n== ② 第二段 + 第三段真实输出 ==")
print('ROC-AUC =', round(roc_auc(y, score), 3),
      ' PR 曲线下面积 =', round(avg_precision(y, score), 3))
for th in (1.5, 0.9, 0.5):
    p = (score >= th).astype(int)
    acc, prec, rec, f1 = prf(y, p)
    print(f'阈值={th} 预测为正={int(p.sum())} 条',
          f'准确率={acc:.3f} 精确率={prec:.3f} 召回率={rec:.3f} F1={f1:.3f}')

print("\n== ③ 和 sklearn 对账 ==")
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_fscore_support
print(f"  ROC-AUC: 手写 {roc_auc(y, score):.6f} vs sklearn {roc_auc_score(y, score):.6f}")
print(f"  AP:      手写 {avg_precision(y, score):.6f} vs sklearn {average_precision_score(y, score):.6f}")
p = (score >= 0.9).astype(int)
pr, rc, f1, _ = precision_recall_fscore_support(y, p, average='binary', zero_division=0)
print(f"  阈值0.9 精确/召回/F1: 手写 {prf(y, p)[1]:.6f}/{prf(y, p)[2]:.6f}/{prf(y, p)[3]:.6f}"
      f" vs sklearn {pr:.6f}/{rc:.6f}/{f1:.6f}")
print(f"  乱猜全判正的 AP 基线 = 正例占比 = {y.mean():.3f}；sklearn AP = {average_precision_score(y, score):.3f}")

print("\n== ④ 中间档：阈值全扫描（TP/FP/精确率/召回率/F1）==")
print(f"{'阈值':>7} {'判正数':>7} {'TP':>4} {'FP':>5} {'精确率':>8} {'召回率':>8} {'F1':>7} {'准确率':>8}")
for th in (3.0, 2.5, 2.0, 1.5, 1.2, 1.0, 0.9, 0.8, 0.6, 0.5, 0.3, 0.0, -0.5, -1.5):
    p = (score >= th).astype(int)
    TP, FP, FN, TN = conf(y, p)
    acc, prec, rec, f1 = prf(y, p)
    print(f"{th:>7.1f} {int(p.sum()):>7} {TP:>4} {FP:>5} {prec:>8.3f} {rec:>8.3f} {f1:>7.3f} {acc:>8.3f}")

best = max((th for th in np.linspace(-2, 3, 501)), key=lambda t: prf(y, (score >= t).astype(int))[3])
acc, prec, rec, f1 = prf(y, (score >= best).astype(int))
print(f"  F1 最高的阈值 = {best:.4f} → 精确率 {prec:.3f} 召回率 {rec:.3f} F1 {f1:.3f}"
      f"（预测为正 {int((score >= best).sum())} 条）")

print("\n== ⑤ ROC 虚高 vs PR 诚实：把正例比例改掉会怎样 ==")
for npos in (10, 50, 200):
    yy = np.array([1] * npos + [0] * (1000 - npos))
    ss = np.concatenate([rng.normal(1.5, 1, npos), rng.normal(0, 1, 1000 - npos)])
    print(f"  正例 {npos:>3} 条（{npos / 10:.1f}%）: ROC-AUC={roc_auc(yy, ss):.3f} "
          f"AP={avg_precision(yy, ss):.3f} 乱猜基线 AP={yy.mean():.3f}  AP/基线={avg_precision(yy, ss) / yy.mean():.1f} 倍")

print("\n== ⑥ class weight / 重采样能不能救（用逻辑回归真跑）==")
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
rs = np.random.default_rng(0)
X = rs.normal(0, 1, (1000, 4))
pos = rs.integers(0, 1000, 10)
yt = np.zeros(1000, dtype=int)
yt[pos] = 1
X[pos] += 1.2                      # 让正例略微偏移，模型有的可学

for name, m in (("默认", LogisticRegression(max_iter=2000)),
                ("class_weight=balanced", LogisticRegression(class_weight='balanced', max_iter=2000)),
                ("决策树不限深", DecisionTreeClassifier(random_state=0)),
                ("决策树+balanced", DecisionTreeClassifier(class_weight='balanced', random_state=0))):
    mm = m.fit(X, yt)
    p = mm.predict(X)
    TP, FP, FN, TN = conf(yt, p)
    acc, prec, rec, f1 = prf(yt, p)
    print(f"  {name:<22} TP={TP:>2} FP={FP:>3} FN={FN:>2} 准确率={acc:.3f} "
          f"精确率={prec:.3f} 召回率={rec:.3f} F1={f1:.3f}")

print("\n== ⑦ 过采样/欠采样只在训练集动，测试集保持 1:99 ==")
from sklearn.utils.resampling import resample
tr = np.arange(1000)
for name, sel in (("原样", tr),
                  ("过采样正例到1:1", np.concatenate([tr, pos, pos])),
                  ("欠采样负例到1:99→1:10", np.concatenate([pos, rs.choice(np.setdiff1d(tr, pos), 100, replace=False)]))):
    m = LogisticRegression(max_iter=2000).fit(X[sel], yt[sel])
    p = m.predict(X)
    acc, prec, rec, f1 = prf(yt, p)
    print(f"  {name:<26} 训练 {len(sel):>4} 条 → 测试集上 精确率={prec:.3f} 召回率={rec:.3f} F1={f1:.3f}")
