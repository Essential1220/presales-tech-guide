# 4.11 去重：带标注玩具语料上扫阈值，看召回与误杀的取舍
import hashlib
import random

import numpy as np

# 演示口径与系数均为教学用途，不是任何论文的拟合值。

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
