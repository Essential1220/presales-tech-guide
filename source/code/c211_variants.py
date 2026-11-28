# -*- coding: utf-8 -*-
"""2.11 核实：正文代码真实输出、z-score/min-max 手算表、IQR 检出与三种处置的后果、
标签编码 vs 独热（线性模型）、泄漏在漂移数据上怎么掩盖问题、sklearn 对账。"""
import numpy as np

print("=" * 62)
print("① 正文代码块真实输出")
print("=" * 62)
a = np.array([1.70, 60.0])
b = np.array([1.80, 62.0])
print('身高用米  两点距离 =', round(float(np.linalg.norm(a - b)), 3))
a_cm = np.array([170.0, 60.0])
b_cm = np.array([180.0, 62.0])
print('身高用厘米 两点距离 =', round(float(np.linalg.norm(a_cm - b_cm)), 3))

X = np.array([[1.70, 60.0], [1.80, 62.0], [1.60, 55.0], [1.75, 70.0]])
mu = X.mean(axis=0)
sd = X.std(axis=0)
print('均值 =', mu, ' 标准差 =', np.round(sd, 4))
Z = (X - mu) / sd
print('标准化后两个人的距离 =', round(float(np.linalg.norm(Z[0] - Z[1])), 3))
mn, mx = X.min(axis=0), X.max(axis=0)
N = (X - mn) / (mx - mn)
print('归一化后取值范围 =', float(N.min()), '~', float(N.max()))
print('身高 1.70 米归一化后 =', round(float(N[0, 0]), 3))

print("\n" + "=" * 62)
print("② 中间档：4 个人两列，逐个算 z-score 和 min-max")
print("=" * 62)
names = ["甲", "乙", "丙", "丁"]
print(f"身高列 μ={mu[0]:.4f} σ={sd[0]:.4f}；体重列 μ={mu[1]:.4f} σ={sd[1]:.4f}")
print(f"身高 min={mn[0]} max={mx[0]} 跨度={mx[0] - mn[0]:.2f}；体重 min={mn[1]} max={mx[1]} 跨度={mx[1] - mn[1]:.0f}")
for i, nm in enumerate(names):
    zh = (X[i, 0] - mu[0]) / sd[0]
    zw = (X[i, 1] - mu[1]) / sd[1]
    nh = (X[i, 0] - mn[0]) / (mx[0] - mn[0])
    nw = (X[i, 1] - mn[1]) / (mx[1] - mn[1])
    print(f"  {nm} 身高{X[i,0]:.2f} → z={zh:+.4f} minmax={nh:.4f} | 体重{X[i,1]:.0f} → z={zw:+.4f} minmax={nw:.4f}")
print(f"  标准化后这列的均值 = {Z[:, 0].mean():.2e}（应为 0），标准差 = {Z[:, 0].std():.4f}（应为 1）")
print(f"  甲乙原始距离 {np.linalg.norm(a - b):.3f} → 标准化后 {np.linalg.norm(Z[0] - Z[1]):.3f} → 归一化后 {np.linalg.norm(N[0] - N[1]):.3f}")

print("\n" + "=" * 62)
print("③ IQR 检出异常值：10 张票价")
print("=" * 62)
fare = np.array([8.05, 7.88, 13.0, 26.0, 30.5, 49.5, 64.98, 153.46, 211.33, 512.33])
q1, q3 = np.percentile(fare, [25, 75])
iqr = q3 - q1
lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
print(f"  排序后 {fare.tolist()}")
print(f"  Q1={q1:.2f} Q3={q3:.2f} IQR={iqr:.2f} → 边界 [{lo:.2f}, {hi:.2f}]")
out = fare[(fare < lo) | (fare > hi)]
print(f"  判为异常 {len(out)} 张: {out.tolist()}  占 {len(out) / len(fare) * 100:.0f}%")
print(f"  3σ 法则：均值 {fare.mean():.2f} 标准差 {fare.std():.1f} → 上界 {fare.mean() + 3 * fare.std():.2f}，"
      f"检出 {int((fare > fare.mean() + 3 * fare.std()).sum())} 张")

print("\n== 三种处置对线性回归的影响（用票价解释存活数，人为造标签）==")
age = np.array([29, 30, 25, 48, 63, 35, 60, 55, 42, 24], dtype=float)
y = 0.5 * age + np.log1p(fare) * 3
Xf = fare.reshape(-1, 1)


def ols(x, yy):
    A = np.column_stack([x, np.ones(len(x))])
    w = np.linalg.lstsq(A, yy, rcond=None)[0]
    pred = A @ w
    return w, float(np.sqrt(np.mean((pred - yy) ** 2))), pred


w_keep, r_keep, p_keep = ols(Xf.ravel(), y)
keep = fare <= hi
w_del, r_del, _ = ols(fare[keep], y[keep])
Xc = np.clip(fare, None, hi)
w_clip, r_clip, p_clip = ols(Xc, y)
print(f"  原样保留   ：斜率 {w_keep[0]:+.4f} 训练 RMSE {r_keep:.4f}")
print(f"  删掉异常行 ：斜率 {w_del[0]:+.4f}（在剩下 {int(keep.sum())} 行上拟合）")
print(f"  截断到 {hi:.1f}：斜率 {w_clip[0]:+.4f} 训练 RMSE {r_clip:.4f}")
print(f"  截断后那 1 张 512 的票被压到 {Xc.max():.1f}，其余 9 张一个没动")

print("\n" + "=" * 62)
print("④ 标签编码 vs 独热：线性模型上的真假顺序")
print("=" * 62)
rs = np.random.default_rng(0)
city = rs.integers(0, 3, 600)
# 三个城市与 y 的关系是「非单调」的：0 低、1 高、2 中
base = np.array([1.0, 9.0, 5.0])
y4 = base[city] + rs.normal(0, 1, 600)
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
lab = city.reshape(-1, 1).astype(float)
m1 = LinearRegression().fit(lab, y4)
oh_encoder = OneHotEncoder(sparse_output=False, drop=None)
oh = oh_encoder.fit_transform(city.reshape(-1, 1))
category_oh = oh_encoder.transform(np.array([[0.0], [1.0], [2.0]]))
m2 = LinearRegression().fit(oh, y4)
print(f"  各城市真实均值 = {np.round(base, 2)}（0 低、1 高、2 中，不是单调）")
print(f"  标签编码 0/1/2 → 模型学到的就是单调递增：预测 {np.round(m1.predict(np.array([[0.], [1.], [2.]])), 2)}")
print(f"  独热三列 → 预测 {np.round(m2.predict(category_oh), 2)}，R²={m1.score(lab, y4):.3f} vs {m2.score(oh, y4):.3f}")
print(f"  真实城市均值 {base} —— 独热近似还原了它，标签编码把城市 2 压成「比 1 更大」")

print("\n== 本例树模型可分开三类，不等于任意编号免疫 ==")
from sklearn.tree import DecisionTreeRegressor
t = DecisionTreeRegressor(max_depth=3, random_state=0).fit(lab, y4)
print(f"  决策树用标签编码：R²={t.score(lab, y4):.3f}（独热线性 {m2.score(oh, y4):.3f}）")
print(f"  决策树在标签编码上的三个预测点 = {np.round(t.predict(np.array([[0.], [1.], [2.]])), 2)}")

print("\n" + "=" * 62)
print("⑤ 泄漏：训练/测试分布不同（漂移）时，全局 fit 会掩盖问题")
print("=" * 62)
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
rs2 = np.random.default_rng(3)
ntr, nte = 800, 800
xtr = rs2.normal(0, 1, (ntr, 2))
yte = (xtr[:, 0] * 2 + rs2.normal(0, 1, ntr) > 0).astype(int)
xte = rs2.normal(2.0, 1, (nte, 2))           # 测试集整体漂移 +2
yte2 = (xte[:, 0] * 2 + rs2.normal(0, 1, nte) > 0).astype(int)
X_leak = np.vstack([xtr, xte])
Y_leak = np.concatenate([yte, yte2])
idx = np.arange(ntr + nte)
itr, ite = idx[:ntr], idx[ntr:]

# 错误：在全数据上 fit scaler + 特征筛选
sc_all = StandardScaler().fit(X_leak)
Xa = sc_all.transform(X_leak)
m_leak = LinearRegression().fit(Xa[itr], Y_leak[itr].astype(float))
# 正确：只在训练集上 fit
sc_tr = StandardScaler().fit(X_leak[itr])
Xb = sc_tr.transform(X_leak)
m_ok = LinearRegression().fit(Xb[itr], Y_leak[itr].astype(float))
print(f"  全局 μ={np.round(sc_all.mean_, 4)}  只用训练集 μ={np.round(sc_tr.mean_, 4)}  差 {np.abs(sc_all.mean_ - sc_tr.mean_).max():.4f}")
print(f"  同一批测试样本、各自拟合的 scaler：全局 fit 准确率={(m_leak.predict(Xa[ite]) > .5).mean():.4f}"
      f" vs 训练侧 fit 准确率={(m_ok.predict(Xb[ite]) > .5).mean():.4f}")
print("  线性回归加截距时，正仿射缩放不改变预测；本例同分不能证明全局 fit 无害。")

print("\n== 特征筛选泄漏（2003 维只有 3 维有用）==")
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
rs3 = np.random.default_rng(0)
X3 = rs3.normal(0, 1, (200, 2003))
Y3 = (X3[:, 0] + X3[:, 1] + X3[:, 2] > 0).astype(int)
cv = StratifiedKFold(5, shuffle=True, random_state=0)
sel = SelectKBest(f_classif, k=20).fit(X3, Y3)
s_bad = cross_val_score(DecisionTreeClassifier(max_depth=3, random_state=0), sel.transform(X3), Y3, cv=cv).mean()
pipe = make_pipeline(SelectKBest(f_classif, k=20), DecisionTreeClassifier(max_depth=3, random_state=0))
s_good = cross_val_score(pipe, X3, Y3, cv=cv).mean()
s_raw = cross_val_score(DecisionTreeClassifier(max_depth=3, random_state=0), X3, Y3, cv=cv).mean()
picked = sel.get_support(indices=True)
print(f"  先在全数据挑 20 维再 CV = {s_bad:.3f} | 锁进 Pipeline = {s_good:.3f} | 不筛选 = {s_raw:.3f}")
print(f"  挑出的 20 维里真正有用的只有 {sum(1 for i in picked if i < 3)} 个")

print("\n" + "=" * 62)
print("⑥ 和 sklearn 对账")
print("=" * 62)
from sklearn.preprocessing import MinMaxScaler
zsk = StandardScaler().fit_transform(X)
msk = MinMaxScaler().fit_transform(X)
print(f"  z-score：手写 vs sklearn 最大差 = {np.abs(Z - zsk).max():.2e}")
print(f"  min-max：手写 vs sklearn 最大差 = {np.abs(N - msk).max():.2e}")
print(f"  标准化后均值 {zsk.mean(0)} 标准差 {zsk.std(0)}")
print(f"  总体标准差(ddof=0)={sd}；样本标准差(ddof=1)={X.std(axis=0, ddof=1)} → sklearn StandardScaler 用 ddof=0")
