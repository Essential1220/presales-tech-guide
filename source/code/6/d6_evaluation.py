# -*- coding: utf-8 -*-
"""Part 6 retrieval metrics on four fixed, hand-labelled questions."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Case:
    query_id: str
    relevant: frozenset[str]
    ranking: tuple[str, ...]


CASES = (
    Case("Q1", frozenset({"A"}), ("X", "A", "B")),
    Case("Q2", frozenset({"B"}), ("B", "A", "C")),
    Case("Q3", frozenset({"C"}), ("A", "X", "C")),
    Case("Q4", frozenset({"C", "D"}), ("A", "B", "D", "C")),
)


def recall_at_k(case, k):
    if not case.relevant:
        return None
    return len(set(case.ranking[:k]).intersection(case.relevant)) / len(case.relevant)


def reciprocal_rank(case):
    if not case.relevant:
        return None
    for rank, doc_id in enumerate(case.ranking, start=1):
        if doc_id in case.relevant:
            return 1.0 / rank
    return 0.0


def hit_at_k(case, k):
    if not case.relevant:
        return None
    return float(bool(set(case.ranking[:k]).intersection(case.relevant)))


def mean_metric(cases, function, k=None):
    values = [function(case) if k is None else function(case, k) for case in cases]
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None


def main():
    print("离线教学：四道人工标注题，固定名次；没有调用生成模型。")
    for case in CASES:
        first = next((rank for rank, doc_id in enumerate(case.ranking, 1)
                      if doc_id in case.relevant), None)
        print(f"{case.query_id}: 相关={sorted(case.relevant)}；排序={case.ranking}；"
              f"首个相关名次={first}；Recall@3={recall_at_k(case, 3):.3f}；"
              f"RR={reciprocal_rank(case):.6f}")
    for k in (1, 3):
        print(f"K={k}: Recall@K={mean_metric(CASES, recall_at_k, k):.6f}；"
              f"Hit@K={mean_metric(CASES, hit_at_k, k):.6f}")
    print(f"MRR={mean_metric(CASES, reciprocal_rank):.6f}")
    no_answer = Case("Q5", frozenset(), ("A",))
    print("无答案题的Recall/MRR/Hit均为None，不塞0凑平均；另测误答率与正确拒答率。",
          recall_at_k(no_answer, 3), reciprocal_rank(no_answer), hit_at_k(no_answer, 3))


if __name__ == "__main__":
    main()
