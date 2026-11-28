# -*- coding: utf-8 -*-
"""2.12 核实：正文代码真实输出、肘部 SSE 全表、轮廓系数、初始值敏感性、
不标准化的后果、非凸形状上 K-Means 与 DBSCAN 的对照、sklearn 对账。"""
import numpy as np

X = np.array([[1, 2], [1.5, 1.8], [5, 8], [8, 8],
              [1, 0.6], [9, 11], [8, 2], [10, 2], [9, 3]])
K = 3
np.random.seed(1)
initial_centers = X[np.random.choice(len(X), K, replace=False)].copy()
centers = initial_centers.copy()

for step in range(10):
    d = np.linalg.norm(X[:, None] - centers[None], axis=2)
    labels = d.argmin(axis=1)
    for k in range(K):
        centers[k] = X[labels == k].mean(axis=0)

print("== ① 正文代码真实输出 ==")
for k in range(K):
    print(f"客群{k}: 中心={centers[k].round(1)}  成员={X[labels == k].tolist()}")

print("\n== ② 中间档：肘部法则 SSE 全表（K=1..9，每次跑 20 遍取最好）==")


def run_km(X, k, seed, iters=50):
    rs = np.random.default_rng(seed)
    idx = rs.choice(len(X), k, replace=False)
    c = X[idx].astype(float).copy()
    for _ in range(iters):
        d = np.linalg.norm(X[:, None] - c[None], axis=2)
        lab = d.argmin(axis=1)
        for j in range(k):
            if (lab == j).any():
                c[j] = X[lab == j].mean(axis=0)
    d = np.linalg.norm(X[:, None] - c[None], axis=2)
    lab = d.argmin(axis=1)
    sse = float(sum(((X[lab == j] - c[j]) ** 2).sum() for j in range(k)))
    return sse, c, lab


best_runs = {}
for k in range(1, 10):
    best = min((run_km(X, k, s) for s in range(20)), key=lambda result: result[0])
    best_runs[k] = best
    print(f"  K={k}: SSE={best[0]:9.2f}")

print("\n== ③ 轮廓系数（与上表同一次最优初始化） ==")
from sklearn.metrics import silhouette_score
for k in range(2, 9):
    sse, c, lab = best_runs[k]
    if len(set(lab)) < 2:
        print(f"  K={k}: 只有一个簇，轮廓系数无定义")
        continue
    print(f"  K={k}: SSE={sse:8.2f}  轮廓系数={silhouette_score(X, lab):.4f}  实际簇数={len(set(lab))}")

print("\n== ④ 初始值敏感：同一个 K=3，20 组初始中心给出多少种结局 ==")
res = {}
for s in range(20):
    sse, c, lab = run_km(X, 3, s)
    res.setdefault(round(sse, 4), 0)
    res[round(sse, 4)] += 1
for sse, n in sorted(res.items()):
    print(f"  SSE={sse:>9} 出现 {n} 次")

print("\n== ⑤ K-Means++ 与随机初始的对照（sklearn）==")
from sklearn.cluster import KMeans
km_rand = KMeans(n_clusters=3, init='random', n_init=1, random_state=0).fit(X)
km_pp = KMeans(n_clusters=3, init='k-means++', n_init=1, random_state=0).fit(X)
print(f"  random 初始化 inertia={km_rand.inertia_:.2f} | k-means++ inertia={km_pp.inertia_:.2f}")
multi = [KMeans(n_clusters=3, init='random', n_init=1, random_state=s).fit(X).inertia_ for s in range(20)]
print(f"  random 跑 20 次 inertia：最好 {min(multi):.2f} 最差 {max(multi):.2f} 均值 {np.mean(multi):.2f}"
      f"  → n_init=10 就是从这类里挑最好")

print("\n== ⑥ 和 sklearn 对账（正文那组 seed=1）==")
km = KMeans(n_clusters=3, init=initial_centers, n_init=1, random_state=0).fit(X)
# 只重排整行，不逐列排序：每一行始终是同一个真实中心。
print(f"  手写 centers（按首坐标排序展示） = {np.round(centers[np.argsort(centers[:, 0])], 2).tolist()}")
print(f"  sklearn 标签 = {km.labels_.tolist()}")
print(f"  sklearn 中心（按首坐标排序展示） = "
      f"{np.round(km.cluster_centers_[np.argsort(km.cluster_centers_[:, 0])], 2).tolist()}  inertia={km.inertia_:.2f}")
print(f"  手写 SSE（按最终 labels 重算）= "
      f"{sum(((X[labels == j] - centers[j]) ** 2).sum() for j in range(K)):.2f}")

print("\n== ⑦ 不标准化会怎样：把第 2 维放大 100 倍 ==")
Xbig = X.astype(float).copy()
Xbig[:, 1] *= 100
_, cb, lb = run_km(Xbig, 3, 0)
print(f"  放大后中心={np.round(cb, 1).tolist()}")
print(f"  放大后分组={lb.tolist()}   原分组={labels.tolist()}")
print(f"  分组是否改变：{(lb != labels).any()}")

print("\n== ⑧ 非凸形状：两个同心圆 ==")
from sklearn.cluster import DBSCAN
rs = np.random.default_rng(0)
r1 = rs.uniform(0, 0.3, 120); a1 = rs.uniform(0, 2 * np.pi, 120)
r2 = rs.uniform(0.8, 1.0, 120); a2 = rs.uniform(0, 2 * np.pi, 120)
Circ = np.array([[r * np.cos(a), r * np.sin(a)] for r, a in zip(np.r_[r1, r2], np.r_[a1, a2])])
y_km = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(Circ)
y_db = DBSCAN(eps=0.18, min_samples=6).fit_predict(Circ)
truth = (np.arange(240) >= 120).astype(int)
from sklearn.metrics import adjusted_rand_score
for nm, yy in (("K-Means", y_km), ("DBSCAN", y_db)):
    print(f"  {nm}: ARI={adjusted_rand_score(truth, yy):.3f}  簇数={len(set(yy.tolist())) - (1 if -1 in yy else 0)}"
          f"{'，噪声点 ' + str(int((yy == -1).sum())) if -1 in yy else ''}")
print(f"  同心圆 SSE：K-Means={float(sum(((Circ[y_km == j] - Circ[y_km == j].mean(0)) ** 2).sum() for j in set(y_km))):.1f}"
      f"  DBSCAN={float(sum(((Circ[y_db == j] - Circ[y_db == j].mean(0)) ** 2).sum() for j in set(y_db) if j != -1)):.1f}"
      "（DBSCAN 的 SSE 不含噪声点，且目标不同，不能直接据此比较优劣）")

print("\n== ⑨ 离群点拉偏质心：均值 vs 中位数 ==")
Y = np.array([[1, 2], [1.5, 1.8], [1, 0.6], [50, 60]])
print(f"  三个近点的均值={Y[:3].mean(0)}，加上 (50,60) 后的均值={Y.mean(0)}  ← 质心被拖走 {np.linalg.norm(Y.mean(0) - Y[:3].mean(0)):.1f}")
print(f"  用逐坐标中位数（不是 K-Medoids）：全体中位数={np.median(Y, axis=0)}  仍贴着人群")
