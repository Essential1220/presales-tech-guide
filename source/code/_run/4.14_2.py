# 4.14-B 离群值与平滑迁移：α 是一个平衡旋钮（SmoothQuant 的核心动作）
import numpy as np

rng = np.random.default_rng(3)
d = 512
W = rng.normal(0, 0.02, (d, d))
X = rng.normal(0, 1.0, (d, d))
X[:, :6] *= 30.0                         # 6 个离群特征列


def sym_q(w, bits=8, per_channel=False):
    qmax = 2 ** (bits - 1) - 1
    scale = (np.abs(w).max(axis=1, keepdims=True)
             if per_channel else np.abs(w).max()) / qmax
    return np.round(w / scale) * scale


def rel(A, B):
    return float(np.linalg.norm(A - B) / np.linalg.norm(B))


Y = X @ W.T
mx, mw = np.abs(X).max(axis=0), np.abs(W).max(axis=0)

print('③ W8A8（权重与激活都 8bit）时，离群列的困难该谁来背')
step = mx.max() / 127
normal = np.abs(X[:, 6:])
print(f"  激活绝对值最大 {mx.max():.1f} → 对称 8bit 的格子宽度（scale）被迫取 {step:.4f}")
print(f"  而正常列的激活绝对值：中位 {np.median(normal):.3f}、90 分位 {np.percentile(normal, 90):.3f}")
print(f"  → 一个格子 {step:.4f} 比大多数激活值还宽：这些数值全被压进 0 和 ±1 两格里")
print(f"  权重列最大值：中位 {np.median(mw):.4f}，最大 {mw.max():.4f}（比激活温和得多）")

print(f"\n  {'α':>5}{'含义':>16}{'端到端相对误差':>16}{'相对 α=0':>12}")
base = None
for a in (0.0, 0.25, 0.5, 0.75, 1.0):
    s = np.where(mw > 0, (mx ** a) / (mw ** (1 - a)), 1.0)   # 每列的迁移量
    X2, W2 = X / s, W * s                                     # 数学上等价：一边除、一边乘
    e = rel(sym_q(X2, 8) @ sym_q(W2, 8, True).T, Y)
    if base is None:
        base = e
    meaning = {0.0: '全留给激活', 1.0: '全推给权重'}.get(a, '按 α 分摊')
    print(f"  {a:>5.2f}{meaning:>16}{e:>16.2e}{e / base:>11.2f}x")
print('  → U 型：α=0 不迁移最差，α=1 把难度全压给权重也变差（权重自己变成离群值），')
print('    最优在中间。平滑迁移不是“越迁越好”，是按两侧承受能力分摊误差。')

print('\n④ 只做权重量化（激活保持 FP16）时，离群列几乎不影响')
print(f"  W4A16 端到端误差：{rel(X @ sym_q(W, 4, True).T, Y):.2e}（激活不量化，绕开最难的一环）")
print('  → 这就是大模型推理首选权重量化的原因：拿到大部分体积收益，避开激活这个坑。')
