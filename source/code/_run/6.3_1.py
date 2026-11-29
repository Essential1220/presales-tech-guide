# -*- coding: utf-8 -*-
"""两路字面分数的离线 RRF toy；不使用 BM25、语义模型或生成模型。"""
from collections import Counter
import re

import numpy as np


docs = ["发票可在控制台自助开具", "退款 7 天内申请", "专票需提供税号", "发票抬头可修改"]
q = "怎么开发票"


def tok(text):
    return re.findall(r"[\u4e00-\u9fff]|[a-zA-Z0-9]+", text)


def kw_score(query, document):
    """查询唯一 token 的字面覆盖率，不是 BM25。"""
    query_tokens = set(tok(query))
    return len(query_tokens & set(tok(document))) / len(query_tokens) if query_tokens else 0.0


def score_routes(documents, query):
    # 文档词表顺序固定；两路都基于相同的字面 token，不具备语义理解。
    vocab = sorted({token for text in documents for token in tok(text)})

    def vec(text):
        counts = Counter(tok(text))
        return np.array([counts[token] for token in vocab], dtype=float)

    vectors = np.array([vec(text) for text in documents]).reshape(len(documents), len(vocab))
    query_vector = vec(query)
    denominators = np.linalg.norm(vectors, axis=1) * np.linalg.norm(query_vector)
    cosine = np.divide(vectors @ query_vector, denominators, out=np.zeros(len(documents)),
                       where=denominators > 0)
    coverage = np.array([kw_score(query, text) for text in documents], dtype=float)
    return coverage, cosine


def positive_ranks(scores):
    # 先排除零分（也排除非有限数），再排名；相同分数按文档 ID 稳定排序。
    return sorted((i for i, score in enumerate(scores) if np.isfinite(score) and score > 0),
                  key=lambda i: (-scores[i], i))


def rrf(rank_lists, k=60):
    """每路每个 ID 只奖励一次；不同路同一 ID 可以累加。k 是平滑常量。"""
    if not np.isfinite(k) or k < 0:
        raise ValueError('RRF k 必须为有限非负数')
    total = {}
    for ranks in rank_lists:
        # 按原始名次计分；重复 ID 只奖励第一次，不压缩后续名次。
        seen = set()
        for rank, doc_id in enumerate(ranks, start=1):
            if doc_id in seen:
                continue
            seen.add(doc_id)
            total[doc_id] = total.get(doc_id, 0.0) + 1 / (k + rank)
    return total


def retrieve(documents, query, top_k=3, k=60):
    coverage, cosine = score_routes(documents, query)
    final = rrf([positive_ranks(coverage), positive_ranks(cosine)], k=k)
    ranked = sorted(final, key=lambda i: (-final[i], i))
    return coverage, cosine, final, ranked[:max(0, top_k)]


def main():
    print("离线词频 toy：覆盖率不是 BM25；词频余弦不是语义检索；没有调用生成模型。")
    coverage, cosine, final, top = retrieve(docs, q, top_k=3, k=60)
    print("字面覆盖率:", coverage.round(3).tolist())
    print("词频余弦:", cosine.round(3).tolist())
    print("RRF：rank 从 1 开始，k=60 是平滑常量；TopK=3 是返回条数。")
    for i in top:
        print(f"RRF 得分 {final[i]:.6f}  {docs[i]}")
    if not top:
        print("无正分候选。")
    print("两路均为字面信号，融合不等于工业级混合检索，也不能证明资料中有答案。")


if __name__ == '__main__':
    main()
