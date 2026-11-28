# 4.14-A 权重量化的基础对比：对称/非对称 × 逐张量/逐通道
import numpy as np

rng = np.random.default_rng(3)
d = 512
W = rng.normal(0, 0.02, (d, d))          # 一层权重
X = rng.normal(0, 1.0, (d, d))
X[:, :6] *= 30.0                         # 6 个离群特征列


def sym_q(w, bits=8, per_channel=False, return_codes=False):
    # 本例支持 2..32 bit；int64 仅便于检查整数码，不是低位打包。
    if isinstance(bits, (bool, np.bool_)) or not isinstance(bits, (int, np.integer)) or not 2 <= bits <= 32:
        raise ValueError('bits must be an integer in [2, 32]')
    qmax = 2 ** (bits - 1) - 1
    scale = (np.abs(w).max(axis=1, keepdims=True)
             if per_channel else np.abs(w).max()) / qmax
    scale = np.where(scale > 0, scale, 1.0)  # 全零张量 / 全零行
    q = np.clip(np.round(w / scale), -qmax, qmax).astype(np.int64)
    return (q, scale) if return_codes else q * scale


def asym_q(w, bits=8, return_codes=False):
    if isinstance(bits, (bool, np.bool_)) or not isinstance(bits, (int, np.integer)) or not 2 <= bits <= 32:
        raise ValueError('bits must be an integer in [2, 32]')
    qmin, qmax = 0, 2 ** bits - 1
    lo, hi = min(float(w.min()), 0.0), max(float(w.max()), 0.0)
    scale = (hi - lo) / qmax if hi > lo else 1.0
    zp = int(np.clip(np.round(-lo / scale), qmin, qmax))
    q = np.clip(np.round(w / scale) + zp, qmin, qmax).astype(np.int64)
    return (q, scale, zp) if return_codes else (q - zp) * scale


def rel(A, B):
    return float(np.linalg.norm(A - B) / np.linalg.norm(B))


print(f'CPU NumPy {np.__version__}，d={d}，seed=3，重构与矩阵乘法 dtype={W.dtype}')
print('仅数值模拟：整数码用 int64 检查，无真实低位打包或量化内核 benchmark。')
print('① 权重重构误差（只看 W 被量化后差多少）')
print(f"{'方法':<22}{'8 bit':>11}{'4 bit':>11}")
for tag, f in (('对称 · 逐张量', lambda w, b: sym_q(w, b)),
               ('对称 · 逐通道', lambda w, b: sym_q(w, b, True)),
               ('非对称 · 逐张量', lambda w, b: asym_q(w, b))):
    print(f"{tag:<22}{rel(f(W, 8), W):>11.2e}{rel(f(W, 4), W):>11.2e}")

print('\n② 单层输出误差：比较 Y = X·Wᵀ，不是整模型任务质量')
Y = X @ W.T
for bits in (8, 4):
    e1 = rel(X @ sym_q(W, bits).T, Y)
    e2 = rel(X @ sym_q(W, bits, True).T, Y)
    print(f"  {bits} bit：逐张量 {e1:.2e}｜逐通道 {e2:.2e}｜误差比（逐张量/逐通道）{e1 / e2:.1f}")
print('  → 本样本逐通道误差较小：每个输出通道独立定 scale；不是对所有数据的保证。')
print('  → 对称与非对称的差异要结合分布、整数码范围与 clipping 判断。')
