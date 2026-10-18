import numpy as np

docs = ["发票可在控制台自助开具", "退款 7 天内申请", "专票需提供税号", "发票抬头可修改"]
q = "怎么开发票"

# ── 第一路：BM25 风格的关键词匹配（字面命中） ──
def kw_score(q, d):
    return sum(1.0 for w in q if w in d) / (len(q) + 1e-9)
kw = np.array([kw_score(q, d) for d in docs])

# ── 第二路：向量语义匹配（此处用字面向量示意，生产用 Embedding） ──
vocab = list({c for s in docs + [q] for c in s})
vec = lambda s: np.array([s.count(c) for c in vocab], dtype=float)
V, vq = np.array([vec(d) for d in docs]), vec(q)
sem = (V @ vq) / (np.linalg.norm(V, axis=1) * np.linalg.norm(vq) + 1e-9)

# ── RRF 融合：只看排名不看分值，两路排名都靠前的胜出 ──
def rrf(rank_list, k=60):
    total = np.zeros(len(docs))
    for ranks in rank_list:
        for rank, idx in enumerate(ranks):
            total[idx] += 1 / (k + rank + 1)
    return total

ranks = [np.argsort(kw)[::-1], np.argsort(sem)[::-1]]
final = rrf(ranks)
for i in np.argsort(final)[::-1]:
    print(f"得分 {final[i]:.4f}  {docs[i]}")
# 单靠关键词搜不出"怎么开发票"，单靠向量搜不准"专票税号"——融合才是工业级做法
