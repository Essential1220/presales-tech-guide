# 4.14-B 离群值与平滑迁移：α 是一个平衡旋钮（SmoothQuant 的核心动作）
import numpy as np

rng = np.random.default_rng(3)
d = 512
W = rng.normal(0, 0.02, (d, d))
X = rng.normal(0, 1.0, (d, d))
X[:, :6] *= 30.0                         # 6 个离群特征列


def sym_q(w, bits=8, per_channel=False, return_codes=False):
    # 本例支持 2..32 bit；int64 仅便于检查整数码，不是低位打包。
    if isinstance(bits, (bool, np.bool_)) or not isinstance(bits, (int, np.integer)) or not 2 <= bits <= 32:
        raise ValueError('bits must be an integer in [2, 32]')
    qmax = 2 ** (bits - 1) - 1
    scale = (np.abs(w).max(axis=1, keepdims=True)
             if per_channel else np.abs(w).max()) / qmax
    scale = np.where(scale > 0, scale, 1.0)
    q = np.clip(np.round(w / scale), -qmax, qmax).astype(np.int64)
    return (q, scale) if return_codes else q * scale


def rel(A, B):
    return float(np.linalg.norm(A - B) / np.linalg.norm(B))


def smoothing_scale(mx, mw, alpha):
    # 零激活列或零权重列的乘积本来为零，取 s=1 保持有限且可逆。
    active = (mx > 0) & (mw > 0)
    s = np.ones_like(mx, dtype=float)
    s[active] = mx[active] ** alpha / mw[active] ** (1 - alpha)
    return s


Y = X @ W.T
mx, mw = np.abs(X).max(axis=0), np.abs(W).max(axis=0)
print(f'CPU NumPy {np.__version__}，d={d}，seed=3，重构与矩阵乘法 dtype={W.dtype}')
print('W8A8/W4A16 仅模拟量化误差：没有实际 FP16 转换、低位打包或量化内核 benchmark。')

print('③ W8A8（权重与激活都 8bit）时，离群列的困难该谁来背')
step = mx.max() / 127
normal = np.abs(X[:, 6:])
print(f"  激活绝对值最大 {mx.max():.1f} → 对称 8bit 的格子宽度（scale）被迫取 {step:.4f}")
print(f"  而正常列的激活绝对值：中位 {np.median(normal):.3f}、90 分位 {np.percentile(normal, 90):.3f}")
print(f"  → 格子宽 {step:.4f}；小于半个格子的值会取整到 0，其余值也受分辨率限制。")
print(f"  权重列最大值：中位 {np.median(mw):.4f}，最大 {mw.max():.4f}（比激活温和得多）")

base = rel(sym_q(X, 8) @ sym_q(W, 8, True).T, Y)
print(f'\n  baseline s=1（不平滑）：单层输出误差 {base:.2e}')
print('  α=0 时 s=1/mw，不是 s=1；α=1 时 s=mx。')
max_equivalence_error = 0.0
for a in (0.0, 0.25, 0.5, 0.75, 1.0):
    s = smoothing_scale(mx, mw, a)
    X2, W2 = X / s, W * s
    equivalence_error = rel(X2 @ W2.T, Y)
    assert equivalence_error < 1e-12
    max_equivalence_error = max(max_equivalence_error, equivalence_error)
    e = rel(sym_q(X2, 8) @ sym_q(W2, 8, True).T, Y)
    print(f'  α={a:.2f}：单层输出误差 {e:.2e}｜相对 baseline {e / base:.2f}x')
print(f'  全精度等价校验：最大相对误差 {max_equivalence_error:.2e}')
print('  → 这里只在五个 α 上比较误差；形状与最优点取决于数据、粒度和校准方案，不保证 U 型。')

print('\n④ W4A16 风格的 weight-only 模拟（激活实际仍为 NumPy float64）')
print(f"  单层输出误差：{rel(X @ sym_q(W, 4, True).T, Y):.2e}")
print('  → 没有激活取整误差，但输出误差 X·(Wq−W)ᵀ 仍可能被离群激活放大。')
print('    本例不代表真实 FP16 计算，也不代表整模型任务质量或硬件加速。')
