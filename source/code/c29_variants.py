# -*- coding: utf-8 -*-
"""2.9 指标对账、合成分数阈值扫描与训练集拟合演示；不含 SMOTE。"""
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


print('无判正时精确率显示 0，采用 zero_division=0 约定；数学上该精确率未定义。')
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
    _, inverse, counts = np.unique(s, return_inverse=True, return_counts=True)
    ends = np.cumsum(counts)
    starts = ends - counts
    rank = ((starts + 1 + ends) / 2)[inverse]
    n_pos, n_neg = int(y.sum()), int((y == 0).sum())
    return (rank[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def avg_precision(y, s):
    order = np.argsort(-s)
    yy, ss = y[order], s[order]
    ends = np.r_[np.flatnonzero(np.diff(ss)) + 1, len(ss)]
    tp = np.cumsum(yy)[ends - 1]
    precision = tp / ends
    return float(np.sum(np.diff(np.r_[0, tp]) * precision) / y.sum())


print("\n== ② 第二段 + 第三段真实输出 ==")
print('ROC-AUC =', round(roc_auc(y, score), 3),
      ' AP（非梯形 PR 面积） =', round(avg_precision(y, score), 3))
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
print(f"  全等分数的 AP 等于正例占比 {y.mean():.3f}；当前评分 AP = {average_precision_score(y, score):.3f}")
print('  正例占比是随机排序 PR 的总体参考水平，不是有限样本随机排序 AP 的恒等式。')

print("\n== ④ 中间档：阈值全扫描（TP/FP/精确率/召回率/F1）==")
print(f"{'阈值':>7} {'判正数':>7} {'TP':>4} {'FP':>5} {'精确率':>8} {'召回率':>8} {'F1':>7} {'准确率':>8}")
for th in (3.0, 2.5, 2.0, 1.5, 1.2, 1.0, 0.9, 0.8, 0.6, 0.5, 0.3, 0.0, -0.5, -1.5):
    p = (score >= th).astype(int)
    TP, FP, FN, TN = conf(y, p)
    acc, prec, rec, f1 = prf(y, p)
    print(f"{th:>7.1f} {int(p.sum()):>7} {TP:>4} {FP:>5} {prec:>8.3f} {rec:>8.3f} {f1:>7.3f} {acc:>8.3f}")

best = max((th for th in np.linspace(-2, 3, 501)), key=lambda t: prf(y, (score >= t).astype(int))[3])
acc, prec, rec, f1 = prf(y, (score >= best).astype(int))
print('阈值在同一批合成分数上探索，不能把候选中最好的结果当作独立验收。')
print(f"  候选网格中 F1 最高的阈值 = {best:.4f} → 精确率 {prec:.3f} 召回率 {rec:.3f} F1 {f1:.3f}"
      f"（预测为正 {int((score >= best).sum())} 条）")

print("\n== ⑤ 不同占比的独立抽样：ROC/AP 同时受样本波动影响 ==")
for npos in (10, 50, 200):
    yy = np.array([1] * npos + [0] * (1000 - npos))
    ss = np.concatenate([rng.normal(1.5, 1, npos), rng.normal(0, 1, 1000 - npos)])
    print(f"  正例 {npos:>3} 条（{npos / 10:.1f}%）: ROC-AUC={roc_auc(yy, ss):.3f} "
          f"AP={avg_precision(yy, ss):.3f} 全等分数 AP={yy.mean():.3f}  AP/全等分数AP={avg_precision(yy, ss) / yy.mean():.1f} 倍")

print("\n== ⑥ 拟合演示：仅在训练数据上评分，不评价泛化 ==")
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

print("\n== ⑦ 重采样后仍在原训练数据上评分；独立留出实验见 c29_fix.py ==")
tr = np.arange(1000)
for name, sel in (("原样", tr),
                  ("正例额外复制两份（非1:1）", np.concatenate([tr, pos, pos])),
                  ("欠采样负例到1:99→1:10", np.concatenate([pos, rs.choice(np.setdiff1d(tr, pos), 100, replace=False)]))):
    m = LogisticRegression(max_iter=2000).fit(X[sel], yt[sel])
    p = m.predict(X)
    acc, prec, rec, f1 = prf(yt, p)
    print(f"  {name:<26} 训练 {len(sel):>4} 条 → 原训练数据 精确率={prec:.3f} 召回率={rec:.3f} F1={f1:.3f}")
