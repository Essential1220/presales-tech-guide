# -*- coding: utf-8 -*-
"""6.2 / 6.3 代码块复跑 + 变体：检索得分、top-k、混合检索权重、RRF 的 k 值。"""
import numpy as np, re, io, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

docs = [
    "退款须在购买后 7 天内申请，超期需走人工审核。",
    "企业版支持私有化部署，最低 32GB 显存起步。",
    "发票可在控制台自助开具，专票需提供税号。",
]
question = "买了 10 天还能退款吗"
tok = lambda s: re.findall(r"[一-鿿]|[a-zA-Z0-9]+", s)
vocab = list({w for s in docs + [question] for w in tok(s)})
vec = lambda s: np.array([s.count(w) for w in vocab], dtype=float)
q, V = vec(question), np.array([vec(c) for c in docs])
scores = (V @ q) / (np.linalg.norm(V, axis=1) * np.linalg.norm(q) + 1e-9)

print('=== 6.2 A 正文口径复跑 ===')
print('   检索得分:', scores.round(2).tolist(), '→ 排序:', np.argsort(-scores).tolist())
print(f'   top1 命中: {docs[int(scores.argmax())]}')
print('\n=== 6.2 B 换个数：换一个"文档里没答案"的问题，得分会怎样 ===')
for qq in ("买了 10 天还能退款吗", "企业版多少钱", "发票抬头能改吗", "今天天气怎么样"):
    vq = vec(qq)
    s = (V @ vq) / (np.linalg.norm(V, axis=1) * np.linalg.norm(vq) + 1e-9)
    print(f'   「{qq}」最高分 {s.max():.3f}｜命中 {docs[int(s.argmax())][:12]}…'
          f'｜{qq} 里的字符有几个出现在全部文档中: {len(set(qq) & set("".join(docs)))}/{len(set(qq))}')

print('\n=== 6.2 C 改哪会坏：词表变了，向量就对不上（检索前 vs 检索后建表）===')
v_before = vec(docs[0])
vocab = list({w for w in tok(docs[2])})            # 只按第三条重建词表
v_after = vec(docs[0])
print(f'   重建词表后维度 {len(v_before)} → {len(v_after)}；'
      f'若此时还拿旧的 query 向量算点积 → 形状 {v_after.shape} vs query 会广播报错或错位')

# ---------- 6.3 ----------
docs2 = ["发票可在控制台自助开具", "退款 7 天内申请", "专票需提供税号", "发票抬头可修改"]
q2 = "怎么开发票"


def kw_score(qs, d):
    return sum(1.0 for w in qs if w in d) / (len(qs) + 1e-9)


kw = np.array([kw_score(q2, d) for d in docs2])
vocab2 = list({c for s in docs2 + [q2] for c in s})
vec2 = lambda s: np.array([s.count(c) for c in vocab2], dtype=float)
V2, vq2 = np.array([vec2(d) for d in docs2]), vec2(q2)
sem = (V2 @ vq2) / (np.linalg.norm(V2, axis=1) * np.linalg.norm(vq2) + 1e-9)


def rrf(rank_list, k=60):
    total = np.zeros(len(docs2))
    for ranks in rank_list:
        for rank, idx in enumerate(ranks):
            total[idx] += 1 / (k + rank + 1)
    return total


print('\n=== 6.3 A 正文口径复跑 ===')
print('   关键词分:', kw.round(3).tolist(), '→ 排序', np.argsort(-kw).tolist())
print('   语义分  :', sem.round(3).tolist(), '→ 排序', np.argsort(-sem).tolist())
fin = rrf([np.argsort(-kw), np.argsort(-sem)])
for i in np.argsort(-fin):
    print(f'   RRF 得分 {fin[i]:.4f}  {docs2[i]}')

print('\n=== 6.3 B 换个数：RRF 的 k 从 60 改到 1 / 10 / 600 ===')
for k in (1, 10, 60, 600):
    f = rrf([np.argsort(-kw), np.argsort(-sem)], k=k)
    print(f'   k={k:<4} 第一名 {docs2[int(np.argmax(f))]}｜前二差 {np.sort(f)[-1] - np.sort(f)[-2]:.4f}'
          f'｜四家得分 {np.round(f,4).tolist()}')

print('\n=== 6.3 C 改哪会坏：把两路排名写成"分值直接相加" ===')
naive = kw / kw.max() + sem / sem.max()
print('   归一化后直接相加:', np.round(naive, 3).tolist(), '→ 第一名', docs2[int(np.argmax(naive))])
print('   RRF 的结果      : 第一名', docs2[int(np.argmax(fin))], '｜两者一致吗:',
      int(np.argmax(naive)) == int(np.argmax(fin)))
print('   若某一路分值全 0（关键词完全没命中）：kw.max() =', float(kw.max()), '→ 除以它会得到',
      np.round(np.zeros(4) / kw.max() if kw.max() else np.array([np.nan] * 4), 2).tolist())
