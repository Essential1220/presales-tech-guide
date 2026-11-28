"""核对 5.4 的边界示例、自我一致性算式与教学成本单位。

只使用标准库和虚构制度，不调用模型、不联网，不包含 API 价格。
在仓库根目录执行：python source/code/5/5.4_prompt_techniques.py
"""

from collections import Counter
import json
import math


POLICY_LIMIT = 200


def check_materials(amount, has_invoice, has_itinerary):
    if amount is not None and (isinstance(amount, bool) or not isinstance(amount, (int, float))
                               or not math.isfinite(amount) or amount < 0):
        raise ValueError("金额必须是有限非负数或 None")
    if not isinstance(has_invoice, bool) or not isinstance(has_itinerary, bool):
        raise ValueError("材料存在标记必须为布尔值；未知不能当成缺失")
    missing = []
    if not has_invoice:
        missing.append("发票")
    if not has_itinerary:
        missing.append("行程记录")
    if amount is None:
        status = "需确认"
    elif amount > POLICY_LIMIT:
        status = "需人工复核"
    elif missing:
        status = "待补充"
    else:
        status = "材料齐备"
    return {
        "amount": amount,
        "amount_within_limit": None if amount is None else amount <= POLICY_LIMIT,
        "status": status,
        "missing_items": missing,
    }


def strict_majority_probability(p, n):
    """n 次独立同 p、二元答案、严格过半才判对的精确概率。"""
    if not 0 <= p <= 1 or not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise ValueError("参数无效")
    return sum(
        math.comb(n, k) * p ** k * (1 - p) ** (n - k)
        for k in range(n // 2 + 1, n + 1)
    )


def majority_vote(answers):
    if not answers:
        raise ValueError("候选答案不能为空")
    counts = Counter(answers)
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    winner, votes = ranked[0]
    tied = len(ranked) > 1 and ranked[1][1] == votes
    return {"winner": None if tied else winner, "votes": votes,
            "counts": dict(counts), "tied": tied,
            "strict_majority": not tied and votes > len(answers) / 2}


def teaching_cost_units(candidate_calls=5, candidate_units=1, summary_units=1):
    """假设每次候选用量和耗时都是 1 个教学单位；不是价格或实测延迟。"""
    if candidate_calls < 1 or candidate_units <= 0 or summary_units < 0:
        raise ValueError("成本单位参数无效")
    candidates = candidate_calls * candidate_units
    return {
        "候选总单位": candidates,
        "含汇总总单位": candidates + summary_units,
        "串行时间单位": candidates + summary_units,
        "理想并行时间单位": candidate_units + summary_units,
    }


def main():
    cases = (
        (120, True, True),
        (180, True, False),
        (200, True, False),
        (260, True, True),
        (260, True, False),
    )
    print("虚构制度边界：")
    for case in cases:
        print(case, "->", json.dumps(check_materials(*case), ensure_ascii=False))

    print("独立二元严格多数：")
    for n in (1, 3, 5):
        print(f"p=0.6, n={n}: {strict_majority_probability(0.6, n):.6f}")
    print("共同错误例：单次正确概率 0.6；共同错误出现时五次全错，否则五次全对，聚合仍为 0.600000")
    print("票数示例不是校准概率：", json.dumps(
        majority_vote(["待补充", "待补充", "材料齐备", "待补充", "待补充"]),
        ensure_ascii=False,
    ))
    print("教学成本单位：", json.dumps(teaching_cost_units(), ensure_ascii=False))
    print("说明：算式与手工样例可以复算，但不证明真实模型投票一定改善。")


if __name__ == "__main__":
    main()
