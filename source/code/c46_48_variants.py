# -*- coding: utf-8 -*-
"""4.6 / 4.7 / 4.8 变体实测：多数票的边界、重复惩罚的周期、窗口挤出与注意力稀释。"""
import numpy as np, sys, math
from math import comb


def maj(p, n, k):
    return sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))


def earliest_visible_round(window, per_turn, turn):
    """等长轮次、整轮删除时，窗口能容纳 floor(window / per_turn) 轮。"""
    return max(1, turn - window // per_turn + 1)


def temperature_distribution(prior, temperature):
    """正温下的 softmax(log(prior) / T)，先平移再缩放以避免数值溢出。"""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('temperature 必须是有限正数')
    log_prior = np.log(np.asarray(prior, dtype=float))
    # 极小正温下非最大项可溢出到 -inf / 下溢为 0，最大项始终为 0 / 1。
    with np.errstate(over='ignore', under='ignore'):
        weights = np.exp((log_prior - log_prior.max()) / temperature)
        return weights / weights.sum()


def attention_weights(q, k):
    """按实际 q/k 维数缩放点积，再做稳定 softmax。"""
    scores = q @ k.T / math.sqrt(q.shape[-1])
    weights = np.exp(scores - scores.max())
    return weights / weights.sum()


def top_k_mass(weights, k=10):
    """最大 k 项的总质量，而非数组开头 k 项。"""
    return float(np.sort(weights)[-k:].sum())


tokens = ['好', '的', '了', '啊']
logits = np.array([2.0, 1.8, 1.6, 1.2])


def gen(penalty=None, n=16):
    out, counts = [], {}
    for _ in range(n):
        l = logits.copy()
        if penalty:
            for tok, c in counts.items():
                if c:
                    l[tokens.index(tok)] /= penalty ** c
        tok = tokens[int(l.argmax())]
        out.append(tok); counts[tok] = counts.get(tok, 0) + 1
    return ''.join(out)


def period(s):
    for k in range(1, len(s) // 2 + 1):
        if s == s[:k] * (len(s) // k) + s[:len(s) % k]:
            return k
    return None


def main():
    print('=== 4.6-A 多数票：单次正确率 p → 投 n 次后的正确率 ===')
    for n in (3, 5, 7, 15):
        row = ' '.join(f'p={p}:{maj(p, n, n // 2 + 1):.3f}' for p in (0.4, 0.5, 0.6, 0.7))
        print(f'   投 {n:>2} 次（过半）  {row}')
    print('   边界检验：p=0.5 时任何 n 的多数票正确率 =', round(maj(0.5, 5, 3), 6))
    print('   反例：p=0.49、投 9 次 →', round(maj(0.49, 9, 5), 4), '（比单次还低）')

    print('\n=== 4.6-B 温度对这个"先验分布"做了什么（稳定正温 softmax(log(prior)/T)）===')
    prior = np.array([0.40, 0.30, 0.20, 0.10])
    for T in (1.0, 0.3, 0.1, 0.03, 1e-6):
        p = temperature_distribution(prior, T)
        print(f'   T={T:<5} → {np.round(p,3).tolist()}｜最大质量 {p.max():.3f}｜熵 '
              f'{-float((p*np.log(p + 1e-12)).sum()):.3f}（上限 ln4={math.log(4):.3f}）')
    try:
        _ = 1 / 0.0
    except ZeroDivisionError as e:
        print('   T=0 → 本机直接 ZeroDivisionError:', e, '（Python 标量层面就崩，轮不到 numpy）')
    with np.errstate(divide='ignore', invalid='ignore'):
        p0 = prior ** np.inf          # 直接取幂得到全零，再归一会出现 0/0
        print('   prior**inf 再归一的数值失败反例（0/0）:', np.round(p0 / p0.sum(), 3).tolist())
    print('   T→0+ 的数学极限（最大先验 0.4 唯一）: [1, 0, 0, 0]')

    print('\n=== 4.7-A 重复惩罚的周期与"罚不动"的临界 ===')
    print('   自定义固定正 logits 的 count-penalty toy：logit /= penalty**count；非通用 API 规则')
    for pen in (None, 1.0, 1.05, 1.2, 1.5, 2.0, 3.0):
        s = gen(pen)
        print(f'   penalty={str(pen):>5}: {s}')
    for pen in (None, 1.05, 2.0):
        s = gen(pen, 16)
        print(f'   penalty={str(pen):>5} 的输出周期 = {period(s)}（词表大小 {len(tokens)}）')
    print('   penalty=0.8（反向：奖励重复）:', gen(0.8, 12), '｜`if penalty:` 遇到 0 或 None 都会跳过惩罚')

    print('\n=== 4.8-A 窗口挤出：每轮 token 数与窗口大小怎么改 ===')
    for win, per in ((128000, 1800), (128000, 400), (32000, 1800), (1000000, 1800)):
        total, first = 0, 1
        ev = None
        for t in range(1, 4001):
            total += per
            while total > win:
                total -= per
                first += 1
                if first == 2 and ev is None:
                    ev = t
        print(f'   窗口 {win//1000:>4}K、每轮 {per:>4} token → 第 1 轮在第 {ev} 轮被挤出｜第 120 轮时最早可见第 '
              f'{earliest_visible_round(win, per, 120)} 轮')

    print('\n=== 4.8-B 注意力稀释：均匀注意力下"那条关键句"分到多少权重 ===')
    for n in (1000, 32000, 128000, 1000000):
        print(f'   上下文 {n:>7,} 个 token：单点均匀权重 = {1/n:.6f}（{1/n*100:.4f}%）'
              f'｜相对 1K 时被摊薄 {n/1000:.0f} 倍')
    rng = np.random.default_rng(0)
    q = rng.standard_normal(64)
    for n in (1000, 128000):
        k = rng.standard_normal((n, 64))
        w = attention_weights(q, k)
        print(f'   随机向量真实 softmax：最大权重 {w.max():.6f}｜前 10 名合计 {top_k_mass(w):.4f}'
              f'｜有效参与数（1/Σw²）≈ {1/float((w**2).sum()):,.0f}')


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
