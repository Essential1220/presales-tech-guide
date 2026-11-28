# -*- coding: utf-8 -*-
"""c414_variants.py —— 4.14 的「换个数自己走一遍」与「改哪会坏」实测脚本。

口径与 4.14 正文一致：d=512 的一层权重 + 带 6 个离群列的激活，np.random.default_rng(3)。
第一段先复现正文数字对账。
"""
import numpy as np

rng = np.random.default_rng(3)
d = 512
W = rng.normal(0, 0.02, (d, d))
X = rng.normal(0, 1.0, (d, d))
X[:, :6] *= 30.0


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


def smoothing_scale(mx, mw, alpha):
    active = (mx > 0) & (mw > 0)
    s = np.ones_like(mx, dtype=float)
    s[active] = mx[active] ** alpha / mw[active] ** (1 - alpha)
    return s


Y = X @ W.T
print(f'CPU NumPy {np.__version__}，d={d}，seed=3，重构与矩阵乘法 dtype={W.dtype}')
print('仅数值模拟，无实际 FP16 转换、低位打包或量化内核 benchmark。')


def table(W_, X_, tag):
    Y_ = X_ @ W_.T
    out = []
    for bits in (8, 4):
        e1 = rel(X_ @ sym_q(W_, bits).T, Y_)
        e2 = rel(X_ @ sym_q(W_, bits, True).T, Y_)
        out.append(f'{bits}bit 逐张量 {e1:.2e} 逐通道 {e2:.2e}（误差比 {e1 / e2:.2f}）')
    print(f'  {tag}：' + '｜'.join(out))


print('【对账】正文①②④ 的数字先复现一遍')
for tag, f in (('对称·逐张量', lambda w, b: sym_q(w, b)),
               ('对称·逐通道', lambda w, b: sym_q(w, b, True)),
               ('非对称·逐张量', lambda w, b: asym_q(w, b))):
    print(f"  权重误差 {tag:<12} 8bit={rel(f(W, 8), W):.2e}  4bit={rel(f(W, 4), W):.2e}")
table(W, X, '单层输出')
print(f"  W4A16 风格模拟，单层输出：{rel(X @ sym_q(W, 4, True).T, Y):.2e}（激活实际为 float64）")

# ────────────────────────── ② 换个数 ──────────────────────────
print('\n【换个数 1】离群列数从 6 改成 0 / 12（离群倍数仍是 30，同一份底样）')
base_X = rng.normal(0, 1.0, (d, d))                      # 固定底样，只动离群列数
for k in (0, 3, 6, 12):
    Xk = base_X.copy()
    Xk[:, :k] *= 30.0
    table(W, Xk, f'离群 {k} 列')

print('\n【换个数 2】离群倍数从 30 改成 5 / 100，α 的最优点会不会挪（同一份底样）')
mx, mw = np.abs(X).max(axis=0), np.abs(W).max(axis=0)
for amp in (5.0, 30.0, 100.0):
    Xa = base_X.copy()
    Xa[:, :6] *= amp
    Ya = Xa @ W.T
    mxa = np.abs(Xa).max(axis=0)
    best, best_a = None, None
    baseline = rel(sym_q(Xa, 8) @ sym_q(W, 8, True).T, Ya)
    print(f'  离群 {amp:>5.0f}×：baseline s=1 单层输出误差 {baseline:.2e}')
    line = []
    max_equivalence_error = 0.0
    for a in (0.0, 0.25, 0.5, 0.75, 1.0):
        s = smoothing_scale(mxa, mw, a)
        equivalence_error = rel((Xa / s) @ (W * s).T, Ya)
        assert equivalence_error < 1e-12
        max_equivalence_error = max(max_equivalence_error, equivalence_error)
        e = rel(sym_q(Xa / s, 8) @ sym_q(W * s, 8, True).T, Ya)
        line.append(f'α={a:.2f}:{e:.2e}')
        if best is None or e < best:
            best, best_a = e, a
    print('    ' + ' '.join(line) + f'  → 本次网格中最优 α={best_a:.2f}')
    print(f'    全精度等价校验：最大相对误差 {max_equivalence_error:.2e}')
print('  α=0 时 s=1/mw，不是无迁移；本次网格最优点不是普适常数，也不保证 U 型。')

print('\n【换个数 3】仅裸权重的理想带宽上限，不是硬件测速')
print('  假设 7e9 参数、batch=1、每步从显存完整读取一次权重、无缓存复用，忽略其他开销。')
print('  FP16 裸权重 14 GB≈13.04 GiB；INT4 理想打包 3.5 GB≈3.26 GiB。')
for bw in (0.9e12, 2.0e12, 3.35e12):
    row = []
    for prec, b in (('FP16', 2), ('INT8', 1), ('INT4', 0.5)):
        w7 = 7e9 * b
        row.append(f'{prec}={bw / w7:.0f}t/s')
    print(f'  假设 {bw / 1e12:.2f} TB/s，7B 单流上限：' + '  '.join(row))
print('  未计 metadata、分组/对齐 rounding、KV、激活、工作区、解包及内核成本；4 倍只是此模型的比值。')

# ────────────────────────── ③ 改哪会坏 ──────────────────────────
def sym_q_bad(w, bits=8):
    qmax = 2 ** (bits - 1) - 1
    scale = np.abs(w).max(axis=0, keepdims=True) / qmax
    return np.round(w / scale) * scale


print('\n【改哪会坏 1】sym_q 的逐通道 axis 写反（axis=0 变成按输入维取范围）')
print('  先看正文那份 512×512 同分布权重（演示数据太规整，bug 被盖住）：')
for bits in (8, 4):
    good = rel(sym_q(W, bits, True), W)
    bad = rel(sym_q_bad(W, bits), W)
    print(f'    {bits}bit：正确 {good:.2e}｜axis 写反 {bad:.2e}（{(bad / good - 1) * 100:+.1f}%）')
print('  再看 512×2048 投影矩阵（手工让后半输入列的幅度小十倍）：')
Wn = np.zeros((512, 2048))
Wn[:, :1024] = rng.normal(0, 0.02, (512, 1024))
Wn[:, 1024:] = rng.normal(0, 0.002, (512, 1024))          # 后半段小一个数量级
Xn = rng.normal(0, 1.0, (300, 2048))
Yn = Xn @ Wn.T
for bits in (8, 4):
    g_w, b_w = rel(sym_q(Wn, bits, True), Wn), rel(sym_q_bad(Wn, bits), Wn)
    g_y, b_y = rel(Xn @ sym_q(Wn, bits, True).T, Yn), rel(Xn @ sym_q_bad(Wn, bits).T, Yn)
    print(f'    {bits}bit｜重构误差：正确 {g_w:.2e}｜axis 写反 {b_w:.2e}（{(b_w / g_w - 1) * 100:+.0f}%）')
    print(f'    {bits}bit｜单层输出误差：正确 {g_y:.2e}｜axis 写反 {b_y:.2e}（{(b_y / g_y - 1) * 100:+.0f}%）'
          + ('  ← 真正的差别在这' if b_y / g_y > 1.05 else ''))
print(f'    512×2048 矩阵上，axis=1（正确）存 512 个 scale，axis=0（写反）存 2048 个 scale')
print('  → 本样本按输入通道取范围反而可能更准；它有 2048 个 scale，按输出通道只有 512 个。')
print('    两者分组方向不同，并非嵌套的粗/细粒度；误差变化还受手工构造的列幅度影响。')
print('    axis=0 本身可作为另一种量化设计，但不能冒充这里约定的“按输出通道”。')
print('    对 W[out,in]，按输出通道的契约是 axis=1；还须检查目标内核是否支持该分组方向。')

print('\n【改哪会坏 2】对称量化的 qmax 用成 2^b − 1（拿非对称的口径算对称）')
for bits in (8, 4):
    qmax_good = 2 ** (bits - 1) - 1
    qmax_bad = 2 ** bits - 1
    sc_bad = np.abs(W).max() / qmax_bad
    q_bad = np.round(W / sc_bad)
    print(f'  {bits}bit：正确格子上限 ±{qmax_good}｜坏写法取整后最大 |q|={int(np.abs(q_bad).max())}'
          f'{"  ← 超出 int" + str(bits) + " 的对称范围，真存成整数会溢出" if np.abs(q_bad).max() > qmax_good else ""}')

print('\n【改哪会坏 3】KV Cache 公式漏乘 K/V 两份')
print('  假设 batch=1、32 层、8 个 KV 头、头维 128、K/V 均为 2 字节、无额外缓存开销。')
for ctx in (4096, 32768, 131072):
    right = ctx * 32 * 2 * 8 * 128 * 2  # K、V 两份，最后的 2 是每元素字节数
    wrong = ctx * 32 * 8 * 128 * 2       # 错误：只计一份
    print(f'  上下文 {ctx // 1024:>4}K：正确 {right / 1024 ** 3:6.2f} GiB｜漏乘 K/V {wrong / 1024 ** 3:6.2f} GiB'
          f'｜少算 {(1 - wrong / right) * 100:.0f}%')
print('  → 128K 的 KV 应为 16 GiB，而非 8 GiB；7B FP16 裸权重为 14 GB≈13.04 GiB。')

print('\n【改哪会坏 4】旧零点恒消写法是错误反例，不是非对称整数表示')
example = np.array([-0.2, 0.0, 0.4, 1.3])
q, sc, zp = asym_q(example, 4, return_codes=True)
print(f'  正确实现：scale={sc:.2f}，整数 zp={zp}，合法整数码 {q.tolist()}')
print(f'  反量化：(q-zp)*scale = {asym_q(example, 4).round(2).tolist()}')
old_with_zp = (np.round(example / sc) + zp) * sc - zp * sc
old_without_zp = np.round(example / sc) * sc
print(f'  旧错误反例的 zp 恒消差 {np.abs(old_with_zp - old_without_zp).max():.2e}')
print('  → 相同的浮点重构不能证明整数表示合法，更不能证明 zero-point 无意义。')
print('    保持相同 [0,15] 码域但漏加 zp，会让负值被 clipping，且改变零的含义：')
wrong = np.clip(np.round(example / sc), 0, 15).astype(np.int64)
print(f'    漏加 zp 的码 {wrong.tolist()}，仍按 (q-zp)*scale 解码得到 {((wrong-zp)*sc).round(2).tolist()}')
positive = np.array([0.2, 0.6, 1.0])
print(f'  全正区间纳入 0：{positive.tolist()} → {asym_q(positive, 4).round(2).tolist()}')
print('  零点规定整数码与实数零的对应；scale、整数零点、取整、clipping 必须一起检查。')
