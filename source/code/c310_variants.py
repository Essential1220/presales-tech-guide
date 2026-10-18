# -*- coding: utf-8 -*-
"""3.10 变体实测：注意力四步的数能不能手推、不归一化会怎样、把分数放大（温度）、换距离打分、exp 溢出。"""
import numpy as np, io, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

H = np.array([[0.9, 0.1, 0.0, 0.0],
              [0.0, 0.9, 0.1, 0.0],
              [0.0, 0.1, 0.9, 0.1],
              [0.0, 0.0, 0.1, 0.9]])
s_t = np.array([0.05, 0.15, 0.7, 0.1])
s_t2 = np.array([0.05, 0.05, 0.1, 0.8])


def softmax(x):
    return np.exp(x) / np.exp(x).sum()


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

print('\n=== D 改哪会坏 3：exp 溢出的临界（k 再大下去）===')
with np.errstate(over='ignore', invalid='ignore'):
    for k in (100, 1000, 3000):
        w = softmax(H @ (s_t * k))
        print(f'  k={k:<5} 权重 = {np.round(w, 3)}')

print('\n=== E 换个数：生成"学习"那一步的完整可手推数字 ===')
e2 = H @ s_t2
a2 = softmax(e2)
print('  e2 =', np.round(e2, 3), '| a2 =', np.round(a2, 3), '| learning 位置', round(a2[3], 3))
print('  手推 e2[3] = 0*0.05 + 0*0.05 + 0.1*0.1 + 0.9*0.8 =', round(0.01 + 0.72, 3))
print('  两步权重之差（deep→learning 移动了多少）:', np.round(a2 - a, 3))

print('\n=== F 改哪会坏 4：把"点积打分"换成"欧氏距离越近越像" ===')
dist = np.linalg.norm(H - s_t, axis=1)
print('  欧氏距离 =', np.round(dist, 3), '→ 最近的是第', int(np.argmin(dist)) + 1, '个位置')
print('  点积最大的位置 =', int(np.argmax(e)) + 1, '｜两种打分给出的"该看谁"一致吗:',
      (int(np.argmin(dist)) == int(np.argmax(e))))
# 造一个不一致的例子
s_probe = np.array([0.5, 0.5, 0.5, 0.5])
d2 = np.linalg.norm(H - s_probe, axis=1)
e3 = H @ s_probe
print('  换 s=[0.5,0.5,0.5,0.5]：距离最近 =', int(np.argmin(d2)) + 1, '｜点积最大 =', int(np.argmax(e3)) + 1)
