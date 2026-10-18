# -*- coding: utf-8 -*-
"""4.11 预训练数据侧：算力怎么在参数和数据之间分、重复检测的准召、混采配比"""
import hashlib
import math
import random

import numpy as np

# ─────────── ① 算力账：最优分配是搜出来的，不是背出来的 ───────────
# 演示用的损失形状（系数为教学口径）：L = E + A/N^0.34 + B/D^0.34
# 算力口径：训练一次 C ≈ 6 · N · D，所以给定 C，N 和 D 只能二选一地互相牵制
E, A, B = 1.69, 400.0, 400.0


def loss(N, D):
    return E + A / N ** 0.34 + B / D ** 0.34


def best_split(C):
    """固定算力 C，扫描 N 找损失最小的分配"""
    grid = [10 ** e for e in [x / 20 for x in range(40, 260)]]
    best = min(grid, key=lambda N: loss(N, C / 6 / N))
    return best, C / 6 / best


print('① 固定算力 C，把 N 扫一遍找最优分配')
print(f"{'算力 C':>9}{'最优参数 N':>13}{'最优数据 D':>12}{'D/N':>7}{'N/C^0.5':>10}{'D/C^0.5':>10}")
prev = None
for C in (1e20, 1e21, 1e22, 1e23, 1e24):
    N, D = best_split(C)
    print(f"{C:>9.0e}{N:>13.2e}{D:>12.2e}{D/N:>7.2f}{N/math.sqrt(C):>10.2f}{D/math.sqrt(C):>10.2f}")
print('  → 关键读法：算力每翻 10 倍，最优的 N 和 D 各自只涨约 √10≈3.16 倍，')
print('    也就是最后一列几乎是常数——参数和数据必须一起涨，只堆一头就是浪费算力。')

C = 1e23
Nb, Db = best_split(C)
print(f'\n①b 不照着最优分配来，亏多少（C = {C:.0e}，最优 N = {Nb:.2e}、D = {Db:.2e}、L = {loss(Nb, Db):.4f}）')
for mult in (1e-4, 1e-2, 0.25, 1.0, 4.0, 100.0, 1e4):
    N = Nb * mult
    D = C / 6 / N
    L = loss(N, D)
    tag = ' ← 最优' if abs(mult - 1) < 1e-9 else ''
    print(f"  N = 最优的 {mult:>8.2f} 倍｜D = {D:>9.2e}｜L = {L:.4f}（比最优差 {L - loss(Nb, Db):+.4f}）{tag}")

# ─────────── ② 去重：有标准答案，才能评去重器 ───────────
print('\n② 近似重复检测：造一份带标注的语料，看召回率和误杀率')
random.seed(11)
TOPIC = ['退货政策', '保修范围', '发票开具', '配送时效', '会员积分',
         '上门安装', '延保服务', '以旧换新', '价保规则', '售后客服']
DETAIL = ['签收后七日内', '三十天内', '自购买日起一年', '凭订单号', '节假日顺延',
          '需上传凭证', '限首次购买', '按城市分级', '需实名登记', '不含人为损坏']


def make_docs(n, dup_frac=0.15):
    """高熵语料：每条带唯一编号与金额，保证“原创”之间确实不重复"""
    docs, truth = [], []
    for _ in range(n):
        docs.append('条款%s第%d条：关于%s，%s，%s，限额%d元。' % (
            chr(65 + random.randrange(26)), random.randrange(100000),
            random.choice(TOPIC), random.choice(DETAIL), random.choice(DETAIL),
            random.randrange(100, 99999)))
        truth.append(False)
    n_orig = len(docs)
    for _ in range(int(n * dup_frac)):
        i = random.randrange(n_orig)
        base = docs[i]
        if random.random() < 0.5:
            v = base.replace('：', '，', 1)                        # 近似重复
        else:
            v = base.rstrip('。') + '，以官网公告为准。'            # 轻度扩写
        docs.append(v)
        truth.append(True)
    order = list(range(len(docs)))
    random.shuffle(order)
    return [docs[i] for i in order], [truth[i] for i in order], n_orig


def fingerprint(doc, k=32):
    """字符二元组 → simhash 指纹（整数，便于位运算比距离）"""
    acc = [0] * k
    for t in set(doc[i:i + 2] for i in range(len(doc) - 1)):
        h = int.from_bytes(hashlib.blake2b(t.encode('utf-8'), digest_size=8).digest(), 'big')
        for b in range(k):
            acc[b] += 1 if (h >> b) & 1 else -1
    v = 0
    for b in range(k):
        if acc[b] > 0:
            v |= 1 << b
    return v


docs, truth, n_orig = make_docs(2000)
F = np.array([fingerprint(d) for d in docs], dtype=np.uint32)
X = (F[:, None] ^ F[None, :]).astype(np.uint32)
LUT = np.array([bin(i).count('1') for i in range(256)], dtype=np.uint8)
HD = LUT[X.view(np.uint8).reshape(len(F), len(F), 4)].sum(axis=2)   # 两两汉明距离


def dedup(th):
    kept = np.ones(len(docs), dtype=bool)
    for i in range(len(docs)):
        if not kept[i]:
            continue
        dup = (HD[i, i + 1:] <= th) & kept[i + 1:]
        kept[np.arange(i + 1, len(docs))[dup]] = False
    return kept


print(f"语料 {len(docs)} 篇：原创 {n_orig} 条，人为注入重复 {len(docs)-n_orig} 条"
      f"（{(len(docs)-n_orig)/len(docs):.1%}）")
print(f"{'阈值(位)':>8}{'判掉':>7}{'命中真重复':>10}{'误杀原创':>9}{'召回率':>8}{'误杀率':>8}")
for th in (0, 2, 4, 8, 16):
    kept = dedup(th)
    k = np.array(kept)
    t = np.array(truth)
    dropped = ~k
    tp = int((dropped & t).sum())
    fpx = int((dropped & ~t).sum())
    fn = int((k & t).sum())
    print(f"{th:>8}{int(dropped.sum()):>7}{tp:>10}{fpx:>9}"
          f"{tp/max(1,int(t.sum())):>8.1%}{fpx/n_orig:>8.1%}")
kept4 = dedup(4)
print(f"取阈值 4 时：名义 {sum(map(len, docs)):,} 字符 → 去重后 "
      f"{sum(len(d) for d, k in zip(docs, kept4) if k):,} 字符")
print("  → 阈值越狠，召回上去、误杀也上去。用带标注的样本把这条曲线量出来再定阈值，")
print("    别拿“看起来差不多”当去重标准——把有信息的样本删掉，比留着重复样本更伤。")

# ─────────── ③ 混采配比：没给的领域就是零 ───────────
print('\n③ 数据配比：权重给 0 的那个领域，模型等于没学过')
doms = ['通用网页', '书籍百科', '代码', '中文语料', '行业专业']


def dom_loss(D, floor, scale):
    return None if D <= 0 else floor + scale / (D ** 0.08)


for tag, mix in (('默认配比', [.40, .20, .20, .20, .00]),
                ('调整后配比', [.30, .15, .25, .20, .10])):
    D_total = 2e11
    cells = []
    for i, (d, m) in enumerate(zip(doms, mix)):
        D = D_total * m
        l = dom_loss(D, 1.6 + 0.1 * i, 6 + 1.5 * i)
        cells.append('%s %s' % (d, '未参与训练' if l is None else f'{D/1e9:.0f}B→{l:.2f}'))
    print(f"  {tag}（总 {D_total/1e9:.0f}B token）：" + '｜'.join(cells))
print('  → 把行业专业从 0 提到 0.10，加权总损失几乎不动，但那一格从“完全不会”变成“学到了”。')
print('    配比调优的真实形态不是刷高总分，是补上你业务要的那一格。')
