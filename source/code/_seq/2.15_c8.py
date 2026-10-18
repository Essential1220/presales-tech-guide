z = np.array([0.4, 1.2, -0.3, 0.9, 2.1, -1.1])
y = np.array([1, 1, 0, 1, 1, 0])
x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])   # 单特征，用来看切分点
p = 1 / (1 + np.exp(-z))
g = p - y            # 一阶：错的方向和程度
h = p * (1 - p)      # 二阶：曲率，自信样本(p近0/1)的 h 很小


lam, gamma = 1.0, 0.1
def leaf_w(G, H):        # 最优叶值 w* = -G/(H+lambda)
    return -G / (H + lam)
def score(G, H):         # 这一组叶子的 -1/2 * G^2/(H+lambda)（越小越好）
    return -0.5 * G**2 / (H + lam)


order = np.argsort(x)
xs, gs, hs = x[order], g[order], h[order]
rows = []
for i in range(len(xs) - 1):
    if xs[i] == xs[i+1]:
        continue                                  # 两个点数值相同，切了等于没切
    GL, HL = gs[:i+1].sum(), hs[:i+1].sum()
    GR, HR = gs[i+1:].sum(), hs[i+1:].sum()
    gain = 0.5 * (GL**2/(HL+lam) + GR**2/(HR+lam) - (GL+GR)**2/(HL+HR+lam)) - gamma
    rows.append(((xs[i]+xs[i+1])/2, GL, HL, GR, HR, gain))
best = max(rows, key=lambda r: r[5])


import numpy as np
# 口径：6 个样本，逻辑损失，当前预测分 z（模型已有的累加值），标签 y
z = np.array([0.4, 1.2, -0.3, 0.9, 2.1, -1.1])
y = np.array([1, 1, 0, 1, 1, 0])
x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])   # 单特征，用来看切分点
p = 1 / (1 + np.exp(-z))
g = p - y            # 一阶：错的方向和程度
h = p * (1 - p)      # 二阶：曲率，自信样本(p近0/1)的 h 很小
print("p    :", np.round(p, 3))
print("g    :", np.round(g, 3))
print("h    :", np.round(h, 3))

lam, gamma = 1.0, 0.1
def leaf_w(G, H):        # 最优叶值 w* = -G/(H+lambda)
    return -G / (H + lam)
def score(G, H):         # 这一组叶子的 -1/2 * G^2/(H+lambda)（越小越好）
    return -0.5 * G**2 / (H + lam)

# 候选切分：按 x 排序后在相邻值之间切
order = np.argsort(x)
xs, gs, hs = x[order], g[order], h[order]
rows = []
for i in range(len(xs) - 1):
    if xs[i] == xs[i+1]:
        continue
    GL, HL = gs[:i+1].sum(), hs[:i+1].sum()
    GR, HR = gs[i+1:].sum(), hs[i+1:].sum()
    gain = 0.5 * (GL**2/(HL+lam) + GR**2/(HR+lam) - (GL+GR)**2/(HL+HR+lam)) - gamma
    rows.append(((xs[i]+xs[i+1])/2, GL, HL, GR, HR, gain))
best = max(rows, key=lambda r: r[5])
print("\n候选切分点 → 增益（lambda=1, gamma=0.1）")
for t, GL, HL, GR, HR, gn in rows:
    print(f"  阈值 {t:>4.1f} | 左 G={GL:+.3f} H={HL:.3f} | 右 G={GR:+.3f} H={HR:.3f} | gain={gn:+.5f}")
print(f"\n最佳切分：阈值 {best[0]:.1f}，gain={best[5]:+.5f}")
GL, HL, GR, HR = best[1], best[2], best[3], best[4]
print(f"左叶值 w*={leaf_w(GL,HL):+.3f}，右叶值 w*={leaf_w(GR,HR):+.3f}")

# 一阶版本（h 全部当成 1）的最佳切分
rows1 = []
for i in range(len(xs) - 1):
    if xs[i] == xs[i+1]:
        continue
    GL, nL = gs[:i+1].sum(), i+1
    GR, nR = gs[i+1:].sum(), len(gs)-i-1
    gain = 0.5 * (GL**2/(nL+lam) + GR**2/(nR+lam) - (GL+GR)**2/(len(gs)+lam)) - gamma
    rows1.append(((xs[i]+xs[i+1])/2, gain))
b1 = max(rows1, key=lambda r: r[1])
print(f"一阶（h=1）最佳：阈值 {b1[0]:.1f} gain={b1[1]:+.5f}；二阶最佳：阈值 {best[0]:.1f} gain={best[5]:+.5f}")
print("两者是否一致：", abs(b1[0]-best[0]) < 1e-9)

# 正则项的刹车作用：同一个切分，改 gamma
for gm in (0.0, 0.1, 0.3):
    GL, HL, GR, HR = best[1], best[2], best[3], best[4]
    gain = 0.5 * (GL**2/(HL+lam) + GR**2/(HR+lam) - (GL+GR)**2/(HL+HR+lam)) - gm
    print(f"gamma={gm}: gain={gain:+.5f} → {'分裂被采纳' if gain>0 else '这一刀被拦下，叶子不再长'}")

# 复杂度罚款 Omega = gamma*T + 1/2*lambda*sum(w^2)
for wvals, T, tag in [([2,2,2,2],4,'4 个叶子、叶值都是 2'), ([4,4,4,4],4,'叶值翻倍到 4')]:
    om = 1*T + 0.5*1.0*np.sum(np.array(wvals)**2)
    print(f"{tag}: Omega = 1*{T} + 0.5*1*{np.sum(np.array(wvals)**2):.0f} = {om:.0f}")

# 直方图分桶：精确扫描 vs 8 桶近似的候选点数量
vals = np.sort(x)
bins = np.linspace(vals.min(), vals.max(), 8 + 1)
print(f"\n精确法候选切分点：{len(vals)-1} 个；8 桶直方图候选：{len(bins)-2} 个")


import numpy as np, time, statistics
rng = np.random.default_rng(42)
n = 200_000
x = rng.standard_normal(n)                 # 一个连续特征
g = rng.standard_normal(n)                  # 假装是这一轮的梯度
h = rng.uniform(0.05, 0.25, n)              # 假装是海森值

def exact_scan(x, g, h):
    """精确法：排序后逐候选点累加 G、H，找最佳分裂"""
    o = np.argsort(x)
    xs, gs, hs = x[o], g[o], h[o]
    GL = np.cumsum(gs)[:-1]; HL = np.cumsum(hs)[:-1]
    GR = gs.sum() - GL;      HR = hs.sum() - HL
    gain = 0.5*(GL**2/(HL+1) + GR**2/(HR+1) - (GL+GR)**2/(HL+HR+1))
    k = int(np.argmax(gain))
    return xs[k], gain[k], len(gain)


def hist_scan(x, g, h, bins=256):
    """直方图法：先装桶，只在桶边界上试"""
    lo, hi = x.min(), x.max()
    idx = np.minimum(((x - lo) / (hi - lo) * bins).astype(int), bins - 1)
    G = np.bincount(idx, weights=g, minlength=bins)
    H = np.bincount(idx, weights=h, minlength=bins)
    GL = np.cumsum(G)[:-1]; HL = np.cumsum(H)[:-1]
    GR = G.sum() - GL;      HR = H.sum() - HL
    gain = 0.5*(GL**2/(HL+1) + GR**2/(HR+1) - (GL+GR)**2/(HL+HR+1))
    k = int(np.argmax(gain))
    thr = lo + (k + 1) / bins * (hi - lo)
    return thr, gain[k], bins - 1


def median_ms(fn, *a, reps=31):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(*a); ts.append(time.perf_counter() - t0)
    return statistics.median(ts) * 1000

te_e, ge, ce = exact_scan(x, g, h)
th_h, gh, ch = hist_scan(x, g, h)
print(f"样本数 n = {n:,}")
print(f"精确法：候选点 {ce:,} 个，最佳阈值 {te_e:.4f}，gain={ge:.4f}，中位耗时 {median_ms(exact_scan, x, g, h):.2f} ms")
print(f"直方图：候选点 {ch:,} 个（256 桶），最佳阈值 {th_h:.4f}，gain={gh:.4f}，中位耗时 {median_ms(hist_scan, x, g, h):.2f} ms")
for b in (16, 64, 256, 1024):
    _, gb, cb = hist_scan(x, g, h, b)
    print(f"  {b:>4} 桶：gain={gb:.5f}（精确 {ge:.5f}），候选点 {cb}")


import numpy as np, time, statistics
rng = np.random.default_rng(42)
n = 200_000
x = rng.standard_normal(n)                 # 一个连续特征
g = rng.standard_normal(n)                  # 假装是这一轮的梯度
h = rng.uniform(0.05, 0.25, n)              # 假装是海森值

def exact_scan(x, g, h):
    """精确法：排序后逐候选点累加 G、H，找最佳分裂"""
    o = np.argsort(x)
    xs, gs, hs = x[o], g[o], h[o]
    GL = np.cumsum(gs)[:-1]; HL = np.cumsum(hs)[:-1]
    GR = gs.sum() - GL;      HR = hs.sum() - HL
    gain = 0.5*(GL**2/(HL+1) + GR**2/(HR+1) - (GL+GR)**2/(HL+HR+1))
    k = int(np.argmax(gain))
    return xs[k], gain[k], len(gain)

def hist_scan(x, g, h, bins=256):
    """直方图法：先装桶，只在桶边界上试"""
    lo, hi = x.min(), x.max()
    idx = np.minimum(((x - lo) / (hi - lo) * bins).astype(int), bins - 1)
    G = np.bincount(idx, weights=g, minlength=bins)
    H = np.bincount(idx, weights=h, minlength=bins)
    GL = np.cumsum(G)[:-1]; HL = np.cumsum(H)[:-1]
    GR = G.sum() - GL;      HR = H.sum() - HL
    gain = 0.5*(GL**2/(HL+1) + GR**2/(HR+1) - (GL+GR)**2/(HL+HR+1))
    k = int(np.argmax(gain))
    thr = lo + (k + 1) / bins * (hi - lo)
    return thr, gain[k], bins - 1

def median_ms(fn, *a, reps=31):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(*a); ts.append(time.perf_counter() - t0)
    return statistics.median(ts) * 1000

te_e, ge, ce = exact_scan(x, g, h)
th_h, gh, ch = hist_scan(x, g, h)
print(f"样本数 n = {n:,}")
print(f"精确法：候选点 {ce:,} 个，最佳阈值 {te_e:.4f}，gain={ge:.4f}，中位耗时 {median_ms(exact_scan, x, g, h):.2f} ms")
print(f"直方图：候选点 {ch:,} 个（256 桶），最佳阈值 {th_h:.4f}，gain={gh:.4f}，中位耗时 {median_ms(hist_scan, x, g, h):.2f} ms")
for b in (16, 64, 256, 1024):
    _, gb, cb = hist_scan(x, g, h, b)
    print(f"  {b:>4} 桶：gain={gb:.5f}（精确 {ge:.5f}），候选点 {cb}")
