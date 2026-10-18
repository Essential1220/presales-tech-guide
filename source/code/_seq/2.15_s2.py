import numpy as np, time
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

t0 = time.perf_counter(); te_e, ge, ce = exact_scan(x, g, h); t_exact = time.perf_counter() - t0
t0 = time.perf_counter(); th_h, gh, ch = hist_scan(x, g, h);  t_hist  = time.perf_counter() - t0
print(f"样本数 n = {n:,}")
print(f"精确法：候选点 {ce:,} 个，最佳阈值 {te_e:.4f}，gain={ge:.4f}，耗时 {t_exact*1000:.1f} ms")
print(f"直方图：候选点 {ch:,} 个（256 桶），最佳阈值 {th_h:.4f}，gain={gh:.4f}，耗时 {t_hist*1000:.1f} ms")
print(f"候选点少了 {ce/ch:.0f} 倍，耗时快了 {t_exact/t_hist:.1f} 倍，gain 差 {abs(ge-gh):.5f}")
# 桶数与精度的折中
for b in (16, 64, 256, 1024):
    _, gb, cb = hist_scan(x, g, h, b)
    print(f"  {b:>4} 桶：gain={gb:.5f}（精确 {ge:.5f}），候选点 {cb}")
