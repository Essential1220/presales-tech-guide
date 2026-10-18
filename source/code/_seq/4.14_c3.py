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


# 4.14 量化的工程账：装不装得下、快多少、什么时候不该省
import math

BW = 2.0e12        # 单卡显存带宽 2 TB/s（A100 量级，演示口径）


def bytes_per_param(prec):
    return {'FP32': 4, 'FP16/BF16': 2, 'INT8': 1, 'INT4': 0.5, 'INT2': 0.25}[prec]


print('① 权重体积与单卡可行性（权重 + 少量开销，不含 KV Cache）')
print(f"{'精度':<11}{'7B 权重':>10}{'14B':>9}{'32B':>9}{'70B':>10}{'能塞进 24G 卡吗(7B/14B/32B/70B)':>34}")
for prec in ('FP32', 'FP16/BF16', 'INT8', 'INT4', 'INT2'):
    b = bytes_per_param(prec)
    sizes = {N: N * 1e9 * b / 1024 ** 3 for N in (7, 14, 32, 70)}
    ok = ''.join('√ ' if v <= 24 else '× ' for v in sizes.values())
    print(f"{prec:<11}" + ''.join(f'{v:>10.1f}G' if i == 0 else f'{v:>9.1f}G'
                                  for i, v in enumerate(sizes.values())) + f'{ok:>28}')

print('\n② 每生成一个 token 要把权重读一遍（4.4 的带宽账），所以体积≈速度')
print(f"{'精度':<11}{'7B 每token 读':>14}{'单流上限':>12}{'70B 每token 读':>15}{'单流上限':>12}")
for prec in ('FP16/BF16', 'INT8', 'INT4'):
    b = bytes_per_param(prec)
    w7 = 7e9 * b
    w70 = 70e9 * b
    t7, t70 = w7 / BW * 1000, w70 / BW * 1000
    print(f"{prec:<11}{w7 / 1024**3:>12.1f}G{1000 / t7:>10.0f}t/s"
          f"{w70 / 1024**3:>13.1f}G{1000 / t70:>10.0f}t/s")
print('  → 从 FP16 到 INT4，权重量化直接把 decode 的单流吞吐上限抬 4 倍——')
print('    因为它少搬了 4 倍的数据，而 decode 卡的本来就是搬数据（算术强度极低）。')

print('\n③ 但省的不是白省的：量化档位与代价')
rows = [
    ('FP16 基线', '精度无损', '体积最大，70B 需要多卡', '通用起点'),
    ('INT8 权重量化', '几乎无损', '需要量化工具链与校准', '生产常用'),
    ('INT4（AWQ/GPTQ）', '常见 1–3 个点的任务分下降', '需要校准集；代码/数学类更易掉', '显存紧张、并发要求高'),
    ('W4A16 / GGUF 档', '随 K-quants 档位波动大', 'CPU/端侧推理性能一般', '端侧、个人设备'),
    ('INT4 + 激活也 4bit', '掉点明显，需 QAT 或更好算法', '工程复杂', '一般不建议直接上'),
]
print(f"  {'方案':<20}{'精度代价':<24}{'其他代价':<26}{'适用'}")
for a, b_, c, e in rows:
    print(f"  {a:<20}{b_:<24}{c:<26}{e}")

print('\n④ 一个常被忽略的量：KV Cache 也要量化，而且它随上下文涨')
for ctx in (4096, 32768, 131072):
    kv_fp16 = ctx * 32 * 2 * 8 * 128 * 2          # 32 层、8 KV 头、128 维、K/V 各一份、2 字节
    print(f"  上下文 {ctx // 1024:>3}K：FP16 KV {kv_fp16 / 1024**3:>6.2f} G"
          f" → INT8 {kv_fp16 / 1024**3 / 2:>6.2f} G"
          f" → INT4 {kv_fp16 / 1024**3 / 4:>6.2f} G")
print('  → 7B 模型 FP16 权重约 13 G。128K 上下文的 KV 比权重还大，')
print('    所以“权重量化”只解决一半问题，长上下文的另一半在 KV 上（4.4 的 GQA 同理）。')
