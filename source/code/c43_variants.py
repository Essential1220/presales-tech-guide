# -*- coding: utf-8 -*-
"""4.3 变体实测：玩具五步的数字能否手推、温度会不会改变排序、Top-k 的两种顺序、漏归一化。"""
import numpy as np, io, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

vocab = ['我', '喜欢', '吃', '苹果', '<EOS>']
E = np.array([[1., 0, 0, 0], [0, 1., 0, 0], [0, 0, 1., 0], [0, 0, 0, 1.], [.5, .5, .5, .5]])
Wout = np.array([[0.1, 1.0, 0.4, 0.3, 0.0],
                 [0.2, 0.3, 1.0, 0.4, 0.0],
                 [0.3, 0.2, 0.4, 1.0, 0.0],
                 [0.9, 0.4, 0.3, 0.2, 1.2]])

print('=== A 正文口径复跑（手推对照）===')
for ids, tag in (([0], '我'), ([0, 1], '我 喜欢')):
    X = E[ids]
    Q, K = X @ (np.eye(4) * 1.2), X @ (np.eye(4) * 0.8)
    S = Q @ K.T / 2.0
    A = np.exp(S); A /= A.sum(1, keepdims=True)
    H = A @ (X @ np.eye(4))
    logits = H[-1] @ Wout
    p = np.exp(logits - logits.max()); p /= p.sum()
    print(f'   「{tag}」: S 系数 = 1.2*0.8/2 = {1.2*0.8/2}，行内最大权重 {A.max():.2f}')
    print(f'      logits {np.round(logits,3).tolist()} → softmax {np.round(p,3).tolist()} → 选 {vocab[int(p.argmax())]}')

print('   纯手推第一题：logits 就是 Wout 第一行 [0.1,1.0,0.4,0.3,0.0]；')
print('      exp 后 [1.105,2.718,1.492,1.350,1.000]，和 =', round(sum(np.exp([0.1,1,0.4,0.3,0.0])), 3),
      '→ 0.3552/… 逐项除 →', np.round(np.exp([0.1,1,0.4,0.3,0.0]) / sum(np.exp([0.1,1,0.4,0.3,0.0])), 3))

tokens = ['吃', '读', '看', '听', '游泳']
logits = np.array([3.0, 2.2, 2.0, 1.8, 1.0])
rng = np.random.default_rng(42)

print('\n=== B 正文温度表复跑 + 换个数（T=0.1 / 5）===')
for T in (0.1, 0.5, 1.0, 2.0, 5.0):
    p = np.exp(logits / T); p /= p.sum()
    print(f'   T={T:<4} 概率 {np.round(p,3).tolist()}｜最大概率对应的词 = {tokens[int(p.argmax())]}｜'
          f'熵 {-float((p*np.log(p+1e-12)).sum()):.3f}')

print('\n=== C 关键：温度不改变排序，argmax 永远是原 logits 的最大者 ===')
same = all(int((np.exp(logits / T) / np.exp(logits / T).sum()).argmax()) == int(logits.argmax())
           for T in (0.01, 0.1, 0.5, 1, 2, 10, 1000))
print('   跨 T=0.01~1000 全部一致吗:', same, '｜温度只改"概率分配"，不改"谁第一"')

print('\n=== D 换个数：Top-k=3 时，"先 softmax 再截断"与"先截断再 softmax"等价吗 ===')
p_all = np.exp(logits) / np.exp(logits).sum()
vals, idxs = np.sort(logits)[::-1][:3], np.argsort(-logits)[:3]
after = p_all[idxs] / p_all[idxs].sum()
direct = np.exp(logits[idxs]) / np.exp(logits[idxs]).sum()
print('   先全表 softmax 再截断重归一:', np.round(after, 4).tolist())
print('   直接在 top3 上 softmax     :', np.round(direct, 4).tolist(), '｜一致吗:', np.allclose(after, direct))
print('   截断后被砍掉的概率合计:', round(float(1 - p_all[idxs].sum()), 4))

print('\n=== E 改哪会坏：漏掉 p /= p.sum() ===')
try:
    p = np.exp(logits / 1.0)
    rng.choice(len(tokens), size=100, p=p)
except ValueError as e:
    print('   ValueError:', str(e)[:90])

print('\n=== F 改哪会坏：温度写成 0（除零）与极小 ===')
with np.errstate(divide='ignore', invalid='ignore'):
    p0 = np.exp(logits / 0.0)
    print('   T=0 → exp(logits/0) =', np.round(p0, 2).tolist(), '（全 inf），归一化后', (p0 / p0.sum()).tolist())
    pmini = np.exp(logits / 1e-4); pmini /= pmini.sum()
    print('   T=1e-4 故意未稳定化:', np.round(pmini, 4).tolist(), '（无效分布，不是近似贪心）')
u = logits / 1e-4
pstable = np.exp(u - u.max()); pstable /= pstable.sum()
print('   T=1e-4 稳定 softmax:', pstable.tolist(), '有限且归一:',
      bool(np.isfinite(pstable).all() and np.isclose(pstable.sum(), 1)))
