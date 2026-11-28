# -*- coding: utf-8 -*-
"""2.13 核实：正文代码真实输出、sklearn PCA 对账、鸢尾花贡献率、
四个方向的方差/贡献率/累计、量纲与异常值的影响、降维后信息损失。
复用原 c213_variants.py，修正轴命名、阈值说明与重构时的模型复用。
运行：python -B source/code/2/c213_variants.py；仅用内置数据，不联网。"""
import numpy as np

print("=" * 60)
print("① 正文代码真实输出")
print("=" * 60)
X = np.array([[1, 2], [2, 1], [3, 4], [4, 3]], dtype=float)
mean = X.mean(axis=0)
Xc = X - mean
print("均值:", mean)
print("中心化后:\n", Xc)
C = Xc.T @ Xc / len(Xc)
print("协方差矩阵:\n", C.round(3))
vals, vecs = np.linalg.eigh(C)
order = vals.argsort()[::-1]
vals, vecs = vals[order], vecs[:, order]
print("特征值(各方向方差):", vals.round(3))
print("主成分方向:\n", vecs.round(3))
rate = vals / vals.sum()
print("贡献率:", (rate * 100).round(1), "%")
print("累计贡献率:", (rate.cumsum() * 100).round(1), "%")
Z = Xc @ vecs[:, :1]
print("降维后(只留 PC1):\n", Z.round(3))

Y = np.array([[100, 1.0], [100, 1.5], [100, 2.0]])
C_raw = Y.T @ Y / len(Y)
v_raw = np.linalg.eigh(C_raw)[1][:, ::-1][:, 0]
C_cen = (Y - Y.mean(0)).T @ (Y - Y.mean(0)) / len(Y)
v_cen = np.linalg.eigh(C_cen)[1][:, ::-1][:, 0]
print("未中心化二阶矩的最大方向（非中心化 PCA）:", v_raw.round(3))
print("中心化后 第一主成分:", v_cen.round(3))

P = np.array([[160, 90, 55], [170, 95, 65], [180, 100, 80],
              [150, 85, 45], [175, 98, 72]], dtype=float)
mu2 = P.mean(axis=0)
Pc = P - mu2
print("均值:", mu2)
print("去中心化第一行(A):", Pc[0])
C2 = Pc.T @ Pc / (len(Pc) - 1)
print("协方差矩阵:\n", C2.round(2))
vals2, vecs2 = np.linalg.eigh(C2)
o = vals2.argsort()[::-1]
vals2, vecs2 = vals2[o], vecs2[:, o]
if vecs2[0, 0] < 0:
    vecs2[:, 0] *= -1
if vecs2[2, 1] < 0:
    vecs2[:, 1] *= -1
print("特征值:", [round(float(v), 2) for v in vals2])
print("贡献率(%):", (vals2 / vals2.sum() * 100).round(1))
print("PC1(本批整体测量趋势，不是医学指标):", vecs2[:, 0].round(3))
print("PC2(与 PC1 正交的方向，不自动对应业务含义):", vecs2[:, 1].round(3))
Y2 = Pc @ vecs2[:, :2]
print("降维结果 A~E:\n", Y2.round(2))

print("\n" + "=" * 60)
print("② 和 sklearn 对账")
print("=" * 60)
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
p = PCA(n_components=2).fit(X)
print(f"  4 点例：sklearn explained_variance_={np.round(p.explained_variance_, 4)} "
      f"（n−1 口径）；手写={np.round(vals, 4)}（n 口径），比值={np.round(p.explained_variance_ / vals, 4)}")
print(f"  sklearn components_={np.round(p.components_, 3).tolist()}")
pi = PCA().fit(StandardScaler().fit_transform(P))
print(f"  五人标准化后 PCA 解释方差比 = {np.round(pi.explained_variance_ratio_ * 100, 1)} "
      f"（未标准化时 {np.round(vals2 / vals2.sum() * 100, 1)}）")

print("\n== 鸢尾花：正文那组 72.96/22.85/3.67/0.52 核对 ==")
from sklearn.datasets import load_iris
iris = load_iris()
pi2 = PCA().fit(StandardScaler().fit_transform(iris.data))
ev = pi2.explained_variance_ratio_ * 100
print("  解释方差比(%) =", np.round(ev, 2))
print("  累计(%) =", np.round(np.cumsum(ev), 2))
print("  未标准化时 =", np.round(PCA().fit(iris.data).explained_variance_ratio_ * 100, 2))

print("\n" + "=" * 60)
print("③ 中间档：鸢尾花 4 个方向逐个拆开 + 每人几维")
print("=" * 60)
k95 = int(np.searchsorted(np.cumsum(ev), 95.0) + 1)
print(f"  按 95% 方差阈值取 k={k95}；仅为压缩规则，不保证保住标签信号。")
print(f"  {'方向':<6}{'特征值':>10}{'贡献率':>10}{'累计':>10}{'压缩选择':>10}")
for i in range(4):
    print(f"  PC{i + 1:<3}{pi2.explained_variance_[i]:>10.4f}{ev[i]:>9.2f}%{np.cumsum(ev)[i]:>9.2f}%"
          f"{'本规则保留' if i < k95 else '本规则不保留':>10}")
print(f"  特征值之和 = {pi2.explained_variance_.sum():.4f}（n−1 口径；标准化列按 n 计算方差为 1，故总和为 4×150/149）")

print("\n== 保留 1、2、3 维时的重构误差 ==")
Xs = StandardScaler().fit_transform(iris.data)
for k in (1, 2, 3):
    reducer = PCA(n_components=k).fit(Xs)
    tr = reducer.transform(Xs)
    back = reducer.inverse_transform(tr)
    print(f"  k={k}: 累计贡献率 {np.cumsum(ev)[k - 1]:.2f}%  重构误差(逐点距离均方) = "
          f"{float(((Xs - back) ** 2).sum(1).mean()):.4f}")

print("\n" + "=" * 60)
print("④ 改哪会坏：量纲、异常值、中心化")
print("=" * 60)
raw = np.array([[160, 90, 55], [170, 95, 65], [180, 100, 80], [150, 85, 45], [175, 98, 72]], float)
for nm, M in (("身高从厘米改为米", np.column_stack([raw[:, 0] / 100, raw[:, 1], raw[:, 2]])),
              ("身高从厘米再放大 100 倍", np.column_stack([raw[:, 0] * 100, raw[:, 1], raw[:, 2]]))):
    vv = np.linalg.eigvalsh((M - M.mean(0)).T @ (M - M.mean(0)) / (len(M) - 1))
    vv = vv[::-1]
    print(f"  {nm}: 特征值 {np.round(vv, 4)}  第一主成分贡献率 {vv[0] / vv.sum() * 100:.1f}%")
print("  → 只改单位就会改变未标准化 PCA；主成分仍是多列的加权组合，不能直接当成某一原始列。")

sc = StandardScaler().fit_transform(raw)
v0 = PCA(1).fit(sc).components_[0]
raw_with_outlier = np.vstack([raw, [170, 95, 1000]])
sc2 = StandardScaler().fit_transform(raw_with_outlier)
v1 = PCA(1).fit(sc2).components_[0]
print(f"  无异常值 v1 = {np.round(v0, 3)}")
print(f"  掺进一个体重=1000 后 v1 = {np.round(v1, 3)}  → 体重系数从 {v0[2]:.3f} 变成 {v1[2]:.3f}")
print(f"  掺异常值后 PC1 贡献率 = {PCA().fit(sc2).explained_variance_ratio_[0] * 100:.1f}%  vs 干净 {PCA().fit(sc).explained_variance_ratio_[0] * 100:.1f}%")

print("\n== 中心化前后：3 个点全在 (100, 1~2) ==")
print(f"  未中心化二阶矩（不是协方差） = {np.round(C_raw, 2).tolist()}  最大特征值 {np.linalg.eigvalsh(C_raw)[::-1][0]:.1f}")
print(f"  中心化后协方差 = {np.round(C_cen, 4).tolist()}  最大特征值 {np.linalg.eigvalsh(C_cen)[::-1][0]:.4f}")

print("\n== 坐高从厘米改为米 ==")
mm = np.column_stack([raw[:, 0], raw[:, 1] / 100, raw[:, 2]])
vv = np.linalg.eigvalsh((mm - mm.mean(0)).T @ (mm - mm.mean(0)) / 4)[::-1]
print(f"  坐高用米：特征值 {np.round(vv, 4)}，PC1 贡献率 {vv[0] / vv.sum() * 100:.1f}%（原样是 {vals2[0] / vals2.sum() * 100:.1f}%）")

print("\n" + "=" * 60)
print("⑤ 下游任务：同一 CV 划分比较原特征与折内 PCA")
print("=" * 60)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
y = iris.target
cv = StratifiedKFold(5, shuffle=True, random_state=0)
for nm, model in (("逻辑回归", LogisticRegression(max_iter=2000)),
                  ("决策树", DecisionTreeClassifier(max_depth=4, random_state=0))):
    raw_scores = cross_val_score(make_pipeline(StandardScaler(), model), iris.data, y, cv=cv)
    pca_scores = cross_val_score(make_pipeline(StandardScaler(), PCA(n_components=2), model), iris.data, y, cv=cv)
    print(f"  {nm}: 4 维原特征={raw_scores.mean():.4f}  折内 PCA 2 维={pca_scores.mean():.4f}")

print("\n== 高度共线时：完全共线可不唯一，近似共线会不稳定 ==")
b = np.array([0.624, 0.316, 0.715])
x1 = np.random.default_rng(0).normal(0, 1, 300)
e1 = np.random.default_rng(1).normal(0, 0.01, 300)
e2 = np.random.default_rng(2).normal(0, 0.01, 300)
Xc2 = np.column_stack([x1 + e1, x1 + e2])
yc = 3.0 * x1
w = np.linalg.lstsq(np.column_stack([Xc2, np.ones(300)]), yc, rcond=None)[0]
design = np.column_stack([Xc2, np.ones(300)])
print("  完全共线时：若两列都等于 x1，只能确定两个系数之和为 3；各 1.5 只是无穷多组解之一。")
print(f"  本例加入独立噪声后，设计矩阵秩={np.linalg.matrix_rank(design)}/3，满列秩，OLS 解唯一；"
      f"条件数={np.linalg.cond(design):.1f}，近似共线会使单个系数对数据扰动不稳定，估计方差变大。")
print(f"  本次拟合系数 = {np.round(w[:2], 3)}（和={w[0] + w[1]:.3f}）；唯一不等于估计稳定。")
print(f"  换成 PCA 后的第一主成分单变量回归：斜率 = "
      f"{np.linalg.lstsq(PCA(1).fit_transform(Xc2), yc, rcond=None)[0][0]:.3f}（新坐标斜率，不含原特征因果含义）")
