# -*- coding: utf-8 -*-
"""2.18 补充实测：KNN 换个点走一遍 / 高维距离集中 / AdaBoost 不改权重会怎样"""
import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

# ---------- A KNN：换一个新点自己走一遍 ----------
X = np.array([[1.0, 1.0], [1.5, 2.0], [2.2, 1.2], [3.0, 4.0], [4.0, 3.5]])
y = np.array(['猫', '猫', '猫', '狗', '狗'])
names = ['A(1,1)猫', 'B(1.5,2)猫', 'C(2.2,1.2)猫', 'D(3,4)狗', 'E(4,3.5)狗']
print("=== A KNN 换点 ===")
for p in ([2.5, 2.6], [2.7, 3.2], [2.05, 1.6]):
    p = np.array(p)
    d = np.sqrt(((X - p) ** 2).sum(1))
    order = np.argsort(d)
    print(f"\nP({p[0]},{p[1]})：" + '  '.join(f"{names[i]} {d[i]:.3f}" for i in order))
    for k in (1, 3, 5):
        idx = order[:k]
        cats, cnt = np.unique(y[idx], return_counts=True)
        maj = cats[int(cnt.argmax())]
        w = {'猫': 0.0, '狗': 0.0}
        for j in idx:
            w[str(y[j])] += 1.0 / d[j]
        wt = max(w, key=w.get)
        print(f"   k={k}: 多数票 {maj}（{dict(zip(cats, cnt))}）｜加权 {wt}"
              f"（猫 {w['猫']:.3f} vs 狗 {w['狗']:.3f}）")

# ---------- B 曼哈顿距离 vs 欧氏 ----------
print("\n=== B 距离度量：月牙上欧氏 vs 曼哈顿 ===")
Xm, ym = make_moons(n_samples=800, noise=0.15, random_state=3)
Xtr, Xte, ytr, yte = train_test_split(Xm, ym, test_size=0.35, random_state=0, stratify=ym)


def knn_acc(Atr, atr, Ate, ayte, k, metric):
    if metric == 'euc':
        dd = np.sqrt(((Ate[:, None, :] - Atr[None, :, :]) ** 2).sum(-1))
    else:
        dd = np.abs(Ate[:, None, :] - Atr[None, :, :]).sum(-1)
    near = np.argsort(dd, axis=1)[:, :k]
    pred = np.array([int(np.bincount(atr[q], minlength=2).argmax()) for q in near])
    return float((pred == ayte).mean())


for k in (1, 5, 15, 51):
    print(f"   k={k:>2}: 欧氏 {knn_acc(Xtr, ytr, Xte, yte, k, 'euc'):.3f}"
          f"｜曼哈顿 {knn_acc(Xtr, ytr, Xte, yte, k, 'man'):.3f}")

# ---------- C 高维距离集中 ----------
print("\n=== C 维度越高，最近/最远点的距离差越小 ===")
rng = np.random.default_rng(0)
q = rng.standard_normal(2)
for dim in (2, 5, 10, 50, 200):
    P = rng.standard_normal((2000, dim))
    qq = rng.standard_normal(dim)
    d = np.sqrt(((P - qq) ** 2).sum(1))
    ratio = d.min() / d.max()
    print(f"   {dim:>3} 维：最近 {d.min():.2f} / 最远 {d.max():.2f} = {ratio:.3f}"
          f"｜全部 2000 点里前 5 名与后 5 名的平均距离差 "
          f"{np.sort(d)[-5:].mean() - np.sort(d)[:5].mean():.2f}")

# ---------- D AdaBoost：不改权重 / α 固定为 1 ----------
x = np.arange(10) * 0.2
yab = np.array([-1, -1, -1, 1, 1, 1, 1, -1, -1, -1])


def best_stump(x, y, w):
    best = (None, None, np.inf)
    for t in np.unique(x):
        for pos_right in (True, False):
            pred = np.where((x > t) == pos_right, 1, -1)
            err = float(w[pred != y].sum())
            if err < best[2]:
                best = (t, pred, err)
    return best


def run(mode, rounds=6):
    w = np.ones(len(x)) / len(x)
    score = np.zeros(len(x))
    traj = []
    picks = []
    for _ in range(rounds):
        t, pred, err = best_stump(x, yab, w)
        alpha = 1.0 if mode == 'alpha1' else 0.5 * np.log((1 - err) / max(err, 1e-12))
        score += alpha * pred
        traj.append(float((np.where(score >= 0, 1, -1) == yab).mean()))
        picks.append(f"{'x<' if pred[0] == 1 else 'x>'}{t:.1f}")
        if mode != 'noweight':
            w = w * np.exp(-alpha * yab * pred)
            w /= w.sum()
    return traj, picks


print("\n=== D AdaBoost 三种改法（6 轮）===")
for mode, tag in (('normal', '正常（改权重 + α 按错误率）'),
                  ('noweight', '不改权重（权重始终均匀）'),
                  ('alpha1', 'α 固定为 1（不看错误率）')):
    traj, picks = run(mode)
    print(f"   {tag:<26}准确率轨迹 {' → '.join(f'{a:.2f}' for a in traj)}")
    print(f"      每轮选的桩：{'、'.join(picks)}")

# ---------- E 标签写成 0/1 而不是 ±1 ----------
print("\n=== E 把 y 写成 0/1（忘了换成 ±1）===")
w = np.ones(len(x)) / len(x)
t, pred, err = best_stump(x, np.where(yab == 1, 1, 0), w)
alpha = 0.5 * np.log((1 - err) / max(err, 1e-12))
upd = w * np.exp(-alpha * np.where(yab == 1, 1, 0) * pred)
print(f"   用 0/1 标签时 exp 项里 y·pred 只会是 0 或 -1：判对的点权重下降、"
      f"判错的点权重完全不动（更新后权重 {np.round(upd / upd.sum(), 3)[:5]}...)")
