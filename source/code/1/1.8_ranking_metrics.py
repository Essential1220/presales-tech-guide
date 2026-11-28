# 1.8 配套示例：固定 Top-4 命中数，比较排序改变前后的 NDCG
import numpy as np


def dcg_score(relevance, exponential=False):
    """默认线性增益；可显式切换 2**rel-1，相关度必须有限且非负。"""
    relevance = np.asarray(relevance, dtype=float)
    if relevance.ndim != 1 or not np.isfinite(relevance).all() or np.any(relevance < 0):
        raise ValueError("需要一维有限非负相关度")
    gains = 2 ** relevance - 1 if exponential else relevance
    return float(np.sum(gains / np.log2(np.arange(len(gains)) + 2)))


def ranking_metrics(ranked, liked, n):
    """固定N分母，返回不足N也仍除以N；liked是完整标注相关集合。"""
    if not isinstance(n, (int, np.integer)) or n <= 0:
        raise ValueError("N必须为正整数")
    if len(set(ranked)) != len(ranked):
        raise ValueError("返回列表含重复文档，不能重复计算命中")
    hits = [1 if item in liked else 0 for item in ranked[:n]]
    dcg = dcg_score(hits)
    idcg = sum(1 / np.log2(i + 2) for i in range(min(n, len(liked))))
    return hits, dcg, idcg


liked = {"A", "C"}; N = 4
for name, ranked in [("B A D C E", ["B","A","D","C","E"]), ("A C B D E", ["A","C","B","D","E"])]:
    hits, dcg, idcg = ranking_metrics(ranked, liked, N)
    print("排序 %-10s hits=%s  精准率=%.2f 召回率=%.2f  各项折扣=%s  DCG=%.3f IDCG=%.3f NDCG=%.3f" % (
        name, hits, sum(hits)/N, sum(hits)/len(liked),
        [round(float(1/np.log2(i+2)),3) for i in range(N)], dcg, idcg, dcg/idcg))

for exponential in (False, True):
    actual = dcg_score([3, 0, 2], exponential)
    ideal = dcg_score([3, 2, 0], exponential)
    print(f"分级相关度，指数增益={exponential}：DCG={actual:.3f}，"
          f"IDCG={ideal:.3f}，NDCG={actual / ideal:.3f}")
