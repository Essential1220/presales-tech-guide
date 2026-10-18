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


def sym_q(w, bits=8, per_channel=False):
    qmax = 2 ** (bits - 1) - 1
    scale = (np.abs(w).max(axis=1, keepdims=True)
             if per_channel else np.abs(w).max()) / qmax
    return np.round(w / scale) * scale


def rel(A, B):
    return float(np.linalg.norm(A - B) / np.linalg.norm(B))


Y = X @ W.T


def table(W_, X_, tag):
    Y_ = X_ @ W_.T
    out = []
    for bits in (8, 4):
        e1 = rel(X_ @ sym_q(W_, bits).T, Y_)
        e2 = rel(X_ @ sym_q(W_, bits, True).T, Y_)
        out.append(f'{bits}bit 逐张量 {e1:.2e} 逐通道 {e2:.2e}（好 {e1 / e2:.2f}×）')
    print(f'  {tag}：' + '｜'.join(out))


print('【对账】正文①②④ 的数字先复现一遍')
for tag, f in (('对称·逐张量', lambda w, b: sym_q(w, b)),
               ('对称·逐通道', lambda w, b: sym_q(w, b, True)),
               ('非对称·逐张量', lambda w, b: (lambda lo, hi, sc, zp: (np.round(w / sc) + zp) * sc - zp * sc)(
                   w.min(), w.max(), (w.max() - w.min()) / (2 ** b - 1), np.round(-w.min() / ((w.max() - w.min()) / (2 ** b - 1)))))):
    print(f"  权重误差 {tag:<12} 8bit={rel(f(W, 8), W):.2e}  4bit={rel(f(W, 4), W):.2e}")
table(W, X, '端到端')
print(f"  W4A16 端到端：{rel(X @ sym_q(W, 4, True).T, Y):.2e}（正文 1.35e-01）")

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
    line = []
    for a in (0.0, 0.25, 0.5, 0.75, 1.0):
        s = np.where(mw > 0, (mxa ** a) / (mw ** (1 - a)), 1.0)
        e = rel(sym_q(Xa / s, 8) @ sym_q(W * s, 8, True).T, Ya)
        line.append(f'α={a:.2f}:{e:.2e}')
        if best is None or e < best:
            best, best_a = e, a
    print(f'  离群 {amp:>5.0f}×：' + ' '.join(line) + f'  → 最优 α={best_a:.2f}')

print('\n【换个数 3】显存带宽换成 4090（~0.9 TB/s）与 H100（~3.35 TB/s），单流上限怎么变')
for bw, name in ((0.9e12, 'RTX 4090'), (2.0e12, 'A100(演示口径)'), (3.35e12, 'H100')):
    row = []
    for prec, b in (('FP16', 2), ('INT8', 1), ('INT4', 0.5)):
        w7 = 7e9 * b
        row.append(f'{prec}={1000 / (w7 / bw * 1000):.0f}t/s')
    print(f'  {name:<14}7B 单流：' + '  '.join(row))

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
print('  再看 FFN 那种 512×2048 的升维矩阵（行/列范围天然不同，bug 就露出来）：')
Wn = np.zeros((512, 2048))
Wn[:, :1024] = rng.normal(0, 0.02, (512, 1024))
Wn[:, 1024:] = rng.normal(0, 0.002, (512, 1024))          # 后半段小一个数量级
Xn = rng.normal(0, 1.0, (300, 2048))
Yn = Xn @ Wn.T
for bits in (8, 4):
    g_w, b_w = rel(sym_q(Wn, bits, True), Wn), rel(sym_q_bad(Wn, bits), Wn)
    g_y, b_y = rel(Xn @ sym_q(Wn, bits, True).T, Yn), rel(Xn @ sym_q_bad(Wn, bits).T, Yn)
    print(f'    {bits}bit｜重构误差：正确 {g_w:.2e}｜axis 写反 {b_w:.2e}（{(b_w / g_w - 1) * 100:+.0f}%）')
    print(f'    {bits}bit｜端到端误差：正确 {g_y:.2e}｜axis 写反 {b_y:.2e}（{(b_y / g_y - 1) * 100:+.0f}%）'
          + ('  ← 真正的差别在这' if b_y / g_y > 1.05 else ''))
print(f'    512×2048 矩阵上，axis=1（正确）存 512 个 scale，axis=0（写反）存 2048 个 scale')
print('  → 同分布方阵上两者几乎一样；换个形状就见分晓，但**方向和直觉相反**：')
print('    写反不是让误差变大，而是让误差更低（8bit 低 33%）——因为它悄悄把 scale 数量')
print('    从 512 提到 2048，等于偷换成更细的"逐组量化"，代价是多存 4 倍 scale。')
print('    所以这个 bug 不会报错、还会让指标变好看；只看误差数字挑实现会挑到那个错的。')
print('    真正的判据是语义：Y = X·Wᵀ 的误差该按**输出通道**分组，也就是 axis=1。')

print('\n【改哪会坏 2】对称量化的 qmax 用成 2^b − 1（拿非对称的口径算对称）')
for bits in (8, 4):
    qmax_good = 2 ** (bits - 1) - 1
    qmax_bad = 2 ** bits - 1
    sc_bad = np.abs(W).max() / qmax_bad
    q_bad = np.round(W / sc_bad)
    print(f'  {bits}bit：正确格子上限 ±{qmax_good}｜坏写法取整后最大 |q|={int(np.abs(q_bad).max())}'
          f'{"  ← 超出 int" + str(bits) + " 的对称范围，真存成整数会溢出" if np.abs(q_bad).max() > qmax_good else ""}')

print('\n【改哪会坏 3】KV Cache 公式漏乘 K/V 两份')
for ctx in (4096, 32768, 131072):
    right = ctx * 32 * 2 * 8 * 128 * 2
    wrong = ctx * 32 * 2 * 8 * 128
    print(f'  上下文 {ctx // 1024:>4}K：正确 {right / 1024 ** 3:6.2f} G｜漏乘 2 {wrong / 1024 ** 3:6.2f} G'
          f'｜少算 {(1 - wrong / right) * 100:.0f}%')
print('  → 漏乘之后 128K 的 KV 从 16G 变 8G，"KV 比 7B 权重（13G）还大"这条结论直接翻转。')

print('\n【改哪会坏 4】把 asym_q 的零点 zp 整个删掉，结果会变吗')
lo, hi = W.min(), W.max()
sc = (hi - lo) / (2 ** 8 - 1)
zp = np.round(-lo / sc)
with_zp = (np.round(W / sc) + zp) * sc - zp * sc
without_zp = np.round(W / sc) * sc
print(f'  带零点 {rel(with_zp, W):.6e}｜删掉零点 {rel(without_zp, W):.6e}'
      f'｜两者逐元素最大差 {np.abs(with_zp - without_zp).max():.2e}')
print('  → 零点在这个实现里代数上恒等抵消。所谓"非对称更好"（1.01e-02 vs 1.04e-02）')
print('    全部来自 scale 口径不同（按 [min,max] 跨度 vs 按 max|w|），不是加了零点的功劳。')
