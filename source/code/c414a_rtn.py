# 4.14-A 权重量化的基础对比：对称/非对称 × 逐张量/逐通道
import numpy as np

rng = np.random.default_rng(3)
d = 512
W = rng.normal(0, 0.02, (d, d))          # 一层权重
X = rng.normal(0, 1.0, (d, d))
X[:, :6] *= 30.0                         # 6 个离群特征列


def sym_q(w, bits=8, per_channel=False):
    qmax = 2 ** (bits - 1) - 1
    scale = (np.abs(w).max(axis=1, keepdims=True)
             if per_channel else np.abs(w).max()) / qmax
    return np.round(w / scale) * scale


def asym_q(w, bits=8):
    lo, hi = w.min(), w.max()
    scale = (hi - lo) / (2 ** bits - 1)
    zp = np.round(-lo / scale)
    return (np.round(w / scale) + zp) * scale - zp * scale


def rel(A, B):
    return float(np.linalg.norm(A - B) / np.linalg.norm(B))


print('① 权重重构误差（只看 W 被量化后差多少）')
print(f"{'方法':<22}{'8 bit':>11}{'4 bit':>11}")
for tag, f in (('对称 · 逐张量', lambda w, b: sym_q(w, b)),
               ('对称 · 逐通道', lambda w, b: sym_q(w, b, True)),
               ('非对称 · 逐张量', lambda w, b: asym_q(w, b))):
    print(f"{tag:<22}{rel(f(W, 8), W):>11.2e}{rel(f(W, 4), W):>11.2e}")

print('\n② 端到端误差：模型吃到的是输出 Y = X·Wᵀ，不是 W 本身')
Y = X @ W.T
for bits in (8, 4):
    e1 = rel(X @ sym_q(W, bits).T, Y)
    e2 = rel(X @ sym_q(W, bits, True).T, Y)
    print(f"  {bits} bit：逐张量 {e1:.2e}｜逐通道 {e2:.2e}｜逐通道好 {e1 / e2:.1f} 倍")
print('  → 逐通道更好：它让每个输出通道按自己的范围定 scale，不被全局最大值绑架。')
print('  → 对称与非对称几乎打平，因为权重本来就以 0 为中心——方法优劣看分布，不看名字。')
