"""核对 5.3 的温度、Top-p、Top-k 与报销边界算例。

只使用 NumPy 和手设数据，不调用模型、不联网，也不测量真实 API。
在仓库根目录执行：python source/code/5/5.3_decoding_prompts.py
"""

import math

import numpy as np


CANDIDATES = ("待补充", "材料齐备", "需人工复核", "需确认")
LOGITS = np.array([2.4, 1.8, 1.1, 0.6], dtype=float)


def stable_softmax(logits):
    values = np.asarray(logits, dtype=float)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("logits 必须是一维、非空且有限的数")
    shifted = values - values.max()
    weights = np.exp(shifted)
    return weights / weights.sum()


def temperature_distribution(logits, temperature):
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("温度必须大于 0")
    return stable_softmax(np.asarray(logits, dtype=float) / temperature)


def checked_probabilities(probabilities):
    values = np.asarray(probabilities, dtype=float)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("概率必须是一维、非空且有限的数")
    if np.any(values < 0) or not np.isclose(values.sum(), 1.0):
        raise ValueError("概率必须非负且总和为 1")
    return values


def entropy(probabilities):
    """自然对数熵，单位 nat；不接受未归一化权重。"""
    values = checked_probabilities(probabilities)
    positive = values[values > 0]
    return float(-np.sum(positive * np.log(positive)))


def nucleus_distribution(probabilities, top_p):
    values = checked_probabilities(probabilities)
    if not 0 < top_p <= 1:
        raise ValueError("Top-p 必须在 (0, 1] 内")
    order = np.argsort(-values, kind="stable")
    cumulative = np.cumsum(values[order])
    keep = int(np.searchsorted(cumulative, top_p, side="left")) + 1
    keep = min(keep, values.size)
    kept = np.zeros_like(values)
    kept[order[:keep]] = values[order[:keep]]
    kept /= kept.sum()
    return kept, order[:keep]


def top_k_distribution(probabilities, k):
    values = checked_probabilities(probabilities)
    if not isinstance(k, int) or isinstance(k, bool) or not 1 <= k <= values.size:
        raise ValueError("Top-k 必须是候选范围内的整数")
    order = np.argsort(-values, kind="stable")[:k]
    kept = np.zeros_like(values)
    kept[order] = values[order]
    kept /= kept.sum()
    return kept, order


def check_application(amount, has_invoice, has_itinerary):
    """按本篇虚构 R1—R3 核对；只处理金额与两份材料。"""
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
    elif amount > 200:
        status = "需人工复核"
    elif missing:
        status = "待补充"
    else:
        status = "材料齐备"
    return {"amount": amount, "status": status, "missing_items": missing}


def main():
    print("手设候选：", list(CANDIDATES))
    print("手设 logits：", LOGITS.tolist())
    for temperature in (0.5, 1.0, 2.0):
        probabilities = temperature_distribution(LOGITS, temperature)
        print(
            f"T={temperature:.1f} 概率={[round(float(x), 6) for x in probabilities]} "
            f"熵={entropy(probabilities):.6f}"
        )

    for temperature in (1.0, 2.0):
        probabilities = temperature_distribution(LOGITS, temperature)
        order = np.argsort(-probabilities, kind="stable")
        cumulative = np.cumsum(probabilities[order])
        kept, indices = nucleus_distribution(probabilities, 0.75)
        print(
            f"T={temperature:.1f} Top-p=0.75 累计={[round(float(x), 6) for x in cumulative]} "
            f"保留={[CANDIDATES[int(i)] for i in indices]} "
            f"重归一化={[round(float(x), 6) for x in kept]}"
        )

    probabilities = temperature_distribution(LOGITS, 1.0)
    kept, indices = top_k_distribution(probabilities, 2)
    print(
        "T=1.0 Top-k=2 保留=", [CANDIDATES[int(i)] for i in indices],
        "重归一化=", [round(float(x), 6) for x in kept]
    )

    for amount, invoice, itinerary in ((120, True, True), (180, True, False),
                                       (200, True, False), (260, True, True),
                                       (260, True, False), (None, True, False)):
        print("制度核对：", check_application(amount, invoice, itinerary))
    print("说明：这些概率属于手设 logits，不是整段答案的正确率，也不是真实模型实测。")


if __name__ == "__main__":
    main()
