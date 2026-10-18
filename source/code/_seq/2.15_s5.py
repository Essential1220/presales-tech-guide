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
