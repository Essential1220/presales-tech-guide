# -*- coding: utf-8 -*-
"""3.10 变体实测：注意力四步、归一化、温度、距离打分与 exp 溢出。"""
import numpy as np

H = np.array([[0.9, 0.1, 0.0, 0.0],
              [0.0, 0.9, 0.1, 0.0],
              [0.0, 0.1, 0.9, 0.1],
              [0.0, 0.0, 0.1, 0.9]])
s_t = np.array([0.05, 0.15, 0.7, 0.1])
s_t2 = np.array([0.05, 0.05, 0.1, 0.8])

# F 的二维排名反例：候选长度不同，点积最大不一定距离最近。
q = np.array([1.0, 0.0])
keys = np.array([[1.0, 0.0], [2.0, 1.0]])


def softmax(x):
    """一维有限分数的稳定 softmax：减去最大值不改变归一化比例。"""
    x = np.asarray(x, dtype=float)
    exp_x = np.exp(x - np.max(x))
    return exp_x / exp_x.sum()


def softmax_unsafe(x):
    """朴素 unsafe 版：仅用于 D 段故意演示 exp 溢出及 NaN。"""
    exp_x = np.exp(x)
    return exp_x / exp_x.sum()


def main():
    e = H @ s_t
    a = softmax(e)
    c = a @ H
    print('=== A 正文口径复跑 ===')
    print('  e =', np.round(e, 3), ' 和 =', round(e.sum(), 3))
    print('  a =', np.round(a, 3), ' 和 =', round(a.sum(), 3))
    print('  c =', np.round(c, 3))
    print('  手推 e[2]（deep 那格）= 0*0.05 + 0.1*0.15 + 0.9*0.7 + 0.1*0.1 =',
          round(0 * 0.05 + 0.1 * 0.15 + 0.9 * 0.7 + 0.1 * 0.1, 3))

    print('\n=== B 改哪会坏 1：不做 softmax，直接把分数除以总和 ===')
    a_bad = e / e.sum()
    print('  权重 =', np.round(a_bad, 3), '｜deep 位置', round(a_bad[2], 3), 'vs softmax 版', round(a[2], 3))
    print('  若分数里有负数（把 s_t 换成下面这组）：', end=' ')
    s_neg = np.array([-0.3, 0.1, 0.4, 0.2])
    e_n = H @ s_neg
    print('e =', np.round(e_n, 3), '→ 除总和得到', np.round(e_n / e_n.sum(), 3), '**权重变负数、失去"比例"含义**')

    print('\n=== C 改哪会坏 2：把打分整体放大 k 倍（就是"温度"反着调）===')
    for k in (1, 3, 10, 30):
        w = softmax(H @ (s_t * k))
        print(f'  k={k:<3} 权重 = {np.round(w, 3)}  最大权重 {w.max():.3f}｜熵(越小说明越"非此即彼") '
              f'{-np.sum(w * np.log(w + 1e-12)):.3f}')

    print('\n=== D 改哪会坏 3：朴素 unsafe softmax 的 exp 溢出（故意保留 NaN）===')
    print('  stable 版先减 max：exp 的输入不大于 0，且至少一项为 exp(0)=1。')
    for k in (100, 1000, 3000):
        scores = H @ (s_t * k)
        with np.errstate(over='ignore', invalid='ignore'):
            w_unsafe = softmax_unsafe(scores)
        w_stable = softmax(scores)
        print(f'  k={k:<5} unsafe 权重 = {np.round(w_unsafe, 3)}'
              f'｜stable 权重 = {np.round(w_stable, 3)} 和 = {w_stable.sum():.3f}')

    print('\n=== E 换个数：生成"学习"那一步的完整可手推数字 ===')
    e2 = H @ s_t2
    a2 = softmax(e2)
    print('  e2 =', np.round(e2, 3), '| a2 =', np.round(a2, 3), '| learning 位置', round(a2[3], 3))
    print('  手推 e2[3] = 0*0.05 + 0*0.05 + 0.1*0.1 + 0.9*0.8 =', round(0.01 + 0.72, 3))
    print('  两步权重之差（deep→learning 移动了多少）:', np.round(a2 - a, 3))

    print('\n=== F 改哪会坏 4：把"点积打分"换成"欧氏距离越近越像" ===')
    dist = np.linalg.norm(H - s_t, axis=1)
    print('  原例欧氏距离 =', np.round(dist, 3), '→ 最近的是第', int(np.argmin(dist)) + 1, '个位置')
    print('  原例点积最大的位置 =', int(np.argmax(e)) + 1, '｜两种打分给出的"该看谁"一致吗:',
          (int(np.argmin(dist)) == int(np.argmax(e))))
    scores = keys @ q
    distances = np.linalg.norm(keys - q, axis=1)
    print('  显式反例 q =', q, '｜keys =', keys.tolist())
    print('  点积 =', scores, '→ 点积最大 =', int(np.argmax(scores)) + 1)
    print('  欧氏距离 =', np.round(distances, 3), '（精确为 [0, sqrt(2)]）→ 距离最近 =',
          int(np.argmin(distances)) + 1)
    print('  候选长度不同：范数分别为 1 和 sqrt(5)；点积不是只看方向，也受长度影响。')
    print('  ||key-q||² = ||key||² + ||q||² - 2(key·q)，候选等长可保证两种排名等价，长度不同时则不保证。')


if __name__ == '__main__':
    main()
