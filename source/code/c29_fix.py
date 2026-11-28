# -*- coding: utf-8 -*-
"""2.9 补救手段的合成数据对照：分开训练与留出，但不提供独立验收成绩。"""
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

rs = np.random.default_rng(0)
n = 4000
X = rs.normal(0, 1, (n, 4))
pos = rs.choice(n, 40, replace=False)
y = np.zeros(n, dtype=int)
y[pos] = 1
X[pos] += 1.1                       # 正例整体偏移一点，让规律存在但不轻松

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=1000, random_state=0, stratify=y)
print(f"训练 {len(Xtr)} 条（正例 {int(ytr.sum())}），留出 {len(Xte)} 条（正例 {int(yte.sum())}，"
      f"占 {yte.mean() * 100:.1f}%）——留出集保持合成数据的原始比例")
print('无判正时精确率显示 0，采用 zero_division=0 约定；数学上该精确率未定义。')


def rep(name, p):
    TP = int(((yte == 1) & (p == 1)).sum())
    FP = int(((yte == 0) & (p == 1)).sum())
    FN = int(((yte == 1) & (p == 0)).sum())
    acc = (TP + int(((yte == 0) & (p == 0)).sum())) / len(yte)
    prec = TP / (TP + FP) if TP + FP else 0.0
    rec = TP / (TP + FN) if TP + FN else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    print(f"  {name:<30} 判正 {int(p.sum()):>3} 条 TP={TP:>2} FP={FP:>3} FN={FN:>2} "
          f"准确率={acc:.3f} 精确率={prec:.3f} 召回率={rec:.3f} F1={f1:.3f}")


print("\n== 一、算法层：类别权重 ==")
rep("逻辑回归 默认", LogisticRegression(max_iter=3000).fit(Xtr, ytr).predict(Xte))
rep("逻辑回归 class_weight=balanced",
    LogisticRegression(class_weight='balanced', max_iter=3000).fit(Xtr, ytr).predict(Xte))
w = LogisticRegression(max_iter=3000).fit(Xtr, ytr)
for c in (5, 20, 50):
    Xw = np.vstack([Xtr, Xtr[ytr == 1][:, :] * 0 + Xtr[ytr == 1]]) if False else Xtr
    yw = np.where(ytr == 1, c, 1)
    m = LogisticRegression(max_iter=3000, random_state=0)
    m.fit(np.repeat(Xtr, np.where(ytr == 1, c, 1), axis=0),
          np.repeat(ytr, np.where(ytr == 1, c, 1), axis=0))
    rep(f"正例重复 {c} 份（≈类别权重 {c}）", m.predict(Xte))

print("\n== 二、数据层：重采样（只动训练集）==")
rng2 = np.random.default_rng(1)
pos_idx = np.where(ytr == 1)[0]
neg_idx = np.where(ytr == 0)[0]
for name, sel in (
        ("原样 1:99", np.arange(len(Xtr))),
        ("过采样正例到 1:49.5（有放回补 30 条）",
         np.concatenate([np.arange(len(Xtr)), rng2.choice(pos_idx, 30, replace=True)])),
        ("过采样正例到约 1:3.19（整批额外复制 30 遍）", np.concatenate([np.arange(len(Xtr)), np.tile(pos_idx, 30)])),
        ("欠采样负例到 1:1", np.concatenate([pos_idx, rng2.choice(neg_idx, 30, replace=False)]))):
    rep(name, LogisticRegression(max_iter=3000).fit(Xtr[sel], ytr[sel]).predict(Xte))

print("\n== 三、模型层：深树 vs 随机森林（训练集满分不代表能用）==")
for name, m in (("决策树 不限深", DecisionTreeClassifier(random_state=0)),
                ("决策树 max_depth=3", DecisionTreeClassifier(max_depth=3, random_state=0)),
                ("随机森林 300", RandomForestClassifier(n_estimators=300, random_state=0)),
                ("随机森林 300 + balanced",
                 RandomForestClassifier(n_estimators=300, class_weight='balanced', random_state=0))):
    mm = m.fit(Xtr, ytr)
    tr_acc = mm.score(Xtr, ytr)
    p = mm.predict(Xte)
    TP = int(((yte == 1) & (p == 1)).sum())
    FP = int(((yte == 0) & (p == 1)).sum())
    FN = int(((yte == 1) & (p == 0)).sum())
    prec = TP / (TP + FP) if TP + FP else 0.0
    rec = TP / (TP + FN) if TP + FN else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    print(f"  {name:<26} 训练集准确率={tr_acc:.3f} → 留出集 精确率={prec:.3f} 召回率={rec:.3f} F1={f1:.3f}")

print("\n== 四、阈值移动对同一个模型意味着什么（用随机森林的分数）==")
rf = RandomForestClassifier(n_estimators=300, random_state=0).fit(Xtr, ytr)
s = rf.predict_proba(Xte)[:, 1]
print('同一留出集反复比较模型与阈值，仅为留出集探索，不是独立验收分数；正式阈值应在验证集选择。')
rows = []
for t in (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5):
    p = (s >= t).astype(int)
    TP = int(((yte == 1) & (p == 1)).sum())
    FP = int(((yte == 0) & (p == 1)).sum())
    FN = int(((yte == 1) & (p == 0)).sum())
    prec = TP / (TP + FP) if TP + FP else 0.0
    rec = TP / (TP + FN) if TP + FN else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    rows.append((t, int(p.sum()), TP, FP, FN, prec, rec, f1))
    print(f"  阈值={t:<5} 判正 {int(p.sum()):>3} TP={TP:>2} FP={FP:>3} FN={FN:>2} "
          f"精确率={prec:.3f} 召回率={rec:.3f} F1={f1:.3f}")
bf = max(rows, key=lambda r: r[7])
print(f"  → 候选阈值中 F1 最高的阈值 = {bf[0]}，F1 = {bf[7]:.3f}（默认 0.5 那一档 F1 = {rows[-1][7]:.3f}）")
