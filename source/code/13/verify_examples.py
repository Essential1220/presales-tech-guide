"""核验第十三篇正文中的教学数字与小型机制示例。

只使用 Python 标准库；不访问网络、不加载模型、不训练 GPU。
运行：PYTHONIOENCODING=utf-8 D:/python/python.exe -B source/code/13/verify_examples.py
"""

from __future__ import annotations

import math
import re
from typing import Iterable

LOGITS = [2.0, 1.2, 0.8, 0.3, -1.0]
QA_RECORDS = [
    {"id": 1, "question": "  工号 E001 的住宿标准是什么？  ", "answer": "按城市限额报销，需提供发票。"},
    {"id": 2, "question": "工号 E002 的住宿标准是什么？", "answer": "按城市限额报销，需提供发票。"},
    {"id": 3, "question": "报销需要哪些材料？", "answer": "发票、审批单和行程单。"},
    {"id": 4, "question": "   ", "answer": "忽略空问题。"},
    {"id": 5, "question": "这个制度怎么回事？", "answer": "按公司规定处理。"},
]
Z_95 = 1.959963984540054


def softmax(logits: Iterable[float], temperature: float = 1.0) -> list[float]:
    values = [float(value) for value in logits]
    if not values or not all(math.isfinite(value) for value in values):
        raise ValueError("logits 必须是非空有限数值")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature 必须为有限正数")
    scaled = [value / temperature for value in values]
    maximum = max(scaled)
    exponentials = [math.exp(value - maximum) for value in scaled]
    total = sum(exponentials)
    return [value / total for value in exponentials]


def top_p_filter(probabilities: Iterable[float], top_p: float) -> tuple[list[float], int]:
    values = [float(value) for value in probabilities]
    if not values or any(not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("probabilities 必须是非空非负有限数值")
    if sum(values) <= 0:
        raise ValueError("probabilities 的总和必须为正")
    if not math.isfinite(top_p) or not 0 < top_p <= 1:
        raise ValueError("top_p 必须在 (0, 1] 内")
    order = sorted(range(len(values)), key=lambda index: values[index], reverse=True)
    kept = 0
    cumulative = 0.0
    for index in order:
        kept += 1
        cumulative += values[index]
        if cumulative >= top_p:
            break
    selected = set(order[:kept])
    mass = sum(values[index] for index in selected)
    filtered = [values[index] / mass if index in selected else 0.0 for index in range(len(values))]
    return filtered, kept


def perplexity(target_probabilities: Iterable[float]) -> float:
    values = [float(value) for value in target_probabilities]
    if not values or any(not math.isfinite(value) or not 0 < value <= 1 for value in values):
        raise ValueError("目标概率必须都在 (0, 1] 内")
    mean_negative_log = -sum(math.log(value) for value in values) / len(values)
    return math.exp(mean_negative_log)


def _nonnegative_count(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} 必须是非负整数")
    return value


def binary_metrics(tp: int, tn: int, fp: int, fn: int) -> dict[str, float | None]:
    tp = _nonnegative_count("tp", tp)
    tn = _nonnegative_count("tn", tn)
    fp = _nonnegative_count("fp", fp)
    fn = _nonnegative_count("fn", fn)
    total = tp + tn + fp + fn
    if total == 0:
        raise ValueError("混淆矩阵不能全为零")
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    if precision is None or recall is None:
        f1 = None
    elif precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {
        "accuracy": (tp + tn) / total,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def weight_gb(parameters_billions: float, bytes_per_parameter: float) -> float:
    if parameters_billions < 0 or bytes_per_parameter <= 0:
        raise ValueError("参数量必须非负，字节数必须为正")
    return parameters_billions * bytes_per_parameter


def gb_to_gib(decimal_gb: float) -> float:
    return decimal_gb * 1_000_000_000 / (1024 ** 3)


def clean_qa(records: Iterable[dict]) -> tuple[list[dict], list[dict]]:
    """按正文规则做去空格、工号脱敏、长度过滤、问答组合去重。"""
    cleaned: list[dict] = []
    audit: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for source in records:
        row = {"id": source["id"], "question": source["question"].strip(), "answer": source["answer"].strip()}
        row["question"] = re.sub(r"工号\s*[A-Za-z0-9-]+", "工号 <EMP>", row["question"])
        row["answer"] = re.sub(r"工号\s*[A-Za-z0-9-]+", "工号 <EMP>", row["answer"])
        if not row["question"]:
            audit.append({**row, "action": "remove", "reason": "empty_question"})
            continue
        if not row["answer"]:
            audit.append({**row, "action": "remove", "reason": "empty_answer"})
            continue
        if len(row["question"]) < 4 or len(row["answer"]) < 8:
            audit.append({**row, "action": "remove", "reason": "too_short"})
            continue
        key = (row["question"], row["answer"])
        if key in seen:
            audit.append({**row, "action": "remove", "reason": "duplicate_question_answer"})
            continue
        seen.add(key)
        cleaned.append(row)
        audit.append({**row, "action": "keep", "reason": "passes_rules"})
    return cleaned, audit


def annotation_minutes(
    label_count: int,
    label_minutes: float,
    review_count: int,
    review_minutes: float,
    arbitration_count: int,
    arbitration_minutes: float,
) -> float:
    values = [label_count, review_count, arbitration_count]
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in values):
        raise ValueError("样本数必须是非负整数")
    durations = [label_minutes, review_minutes, arbitration_minutes]
    if any(not math.isfinite(value) or value < 0 for value in durations):
        raise ValueError("耗时必须是非负有限数")
    return label_count * label_minutes + review_count * review_minutes + arbitration_count * arbitration_minutes


def two_proportion_difference(success_a: int, total_a: int, success_b: int, total_b: int) -> dict[str, float]:
    for name, value in (("success_a", success_a), ("total_a", total_a), ("success_b", success_b), ("total_b", total_b)):
        _nonnegative_count(name, value)
    if total_a == 0 or total_b == 0 or success_a > total_a or success_b > total_b:
        raise ValueError("成功数不能超过总数，且两组总数必须为正")
    rate_a = success_a / total_a
    rate_b = success_b / total_b
    difference = rate_b - rate_a
    standard_error = math.sqrt(rate_a * (1 - rate_a) / total_a + rate_b * (1 - rate_b) / total_b)
    margin = Z_95 * standard_error
    return {"difference": difference, "low": difference - margin, "high": difference + margin}


def end_to_end_pass_rate(passed: int, total: int) -> float:
    _nonnegative_count("passed", passed)
    _nonnegative_count("total", total)
    if total == 0 or passed > total:
        raise ValueError("总数必须为正，通过数不能超过总数")
    return passed / total


def complete_response_pass_rate(passed: int, complete: int) -> float:
    return end_to_end_pass_rate(passed, complete)


def unit_effective_cost(total_cost: float, effective_results: int) -> float | None:
    if not math.isfinite(total_cost) or total_cost < 0:
        raise ValueError("总成本必须是非负有限数")
    _nonnegative_count("effective_results", effective_results)
    return total_cost / effective_results if effective_results else None


def wilson_interval(successes: int, total: int) -> tuple[float, float]:
    rate = end_to_end_pass_rate(successes, total)
    denominator = 1 + Z_95 ** 2 / total
    center = (rate + Z_95 ** 2 / (2 * total)) / denominator
    margin = Z_95 * math.sqrt(rate * (1 - rate) / total + Z_95 ** 2 / (4 * total ** 2)) / denominator
    return center - margin, center + margin


def roi_case(
    requests: int = 1000,
    saved_minutes: float = 4,
    review_minutes: float = 1,
    hourly_cost: float = 60,
    monthly_ai_cost: float = 800,
    one_time_cost: float = 20000,
) -> dict[str, float]:
    _nonnegative_count("requests", requests)
    for name, value in (
        ("saved_minutes", saved_minutes), ("review_minutes", review_minutes),
        ("hourly_cost", hourly_cost), ("monthly_ai_cost", monthly_ai_cost), ("one_time_cost", one_time_cost),
    ):
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} 必须是非负有限数")
    gross_saving = requests * saved_minutes / 60 * hourly_cost
    review_cost = requests * review_minutes / 60 * hourly_cost
    net = gross_saving - review_cost - monthly_ai_cost
    return {
        "gross_saving": gross_saving,
        "review_cost": review_cost,
        "net_monthly_benefit": net,
        "simple_payback_months": one_time_cost / net if net > 0 else math.inf,
    }


def run_demo() -> None:
    print("== 13.2 温度与核采样 ==")
    for temperature in (0.2, 1.0, 1.5):
        probabilities = softmax(LOGITS, temperature)
        print(f"temperature={temperature}: " + ", ".join(f"{value:.6f}" for value in probabilities))
    filtered, kept = top_p_filter(softmax(LOGITS, 1.0), 0.8)
    print(f"top_p=0.8: 保留 {kept} 个候选；" + ", ".join(f"{value:.6f}" for value in filtered))

    print("\n== 13.1 指标、困惑度与显存 ==")
    print(f"PPL={perplexity([0.25] * 4):.6f}")
    metrics = binary_metrics(3, 6, 1, 2)
    print(
        "accuracy={accuracy:.6f}, precision={precision:.6f}, recall={recall:.6f}, f1={f1:.6f}".format(**metrics)
    )
    print(f"14B FP16 裸权重={weight_gb(14, 2):.3f} GB；14B INT4 裸权重={weight_gb(14, 0.5):.3f} GB")
    print(f"28 GB = {gb_to_gib(28):.6f} GiB")

    print("\n== 13.4 清洗示例 ==")
    cleaned, audit = clean_qa(QA_RECORDS)
    print(f"输入 {len(QA_RECORDS)} 条，保留 {len(cleaned)}/{len(QA_RECORDS)} 条：{cleaned}")
    print("删除记录：" + str([row for row in audit if row["action"] == "remove"]))
    print(f"删除率={(len(QA_RECORDS) - len(cleaned)) / len(QA_RECORDS):.2%}")

    print("\n== 13.7 标注成本 ==")
    minutes = annotation_minutes(100, 2, 20, 3, 5, 4)
    print(f"标注 {minutes:.0f} 分钟（假设角色费率各不相同）")

    print("\n== 13.3/13.6 小样本 A/B ==")
    ab = two_proportion_difference(80, 100, 84, 100)
    print(
        f"A/B 差值={ab['difference'] * 100:+.2f} 个百分点；"
        f"近似 Wald 95% CI=[{ab['low'] * 100:+.2f}, {ab['high'] * 100:+.2f}] 个百分点"
    )

    print("\n== 13.8/13.12 端到端与不确定性 ==")
    print(f"端到端=7/10={end_to_end_pass_rate(7, 10):.2%}")
    print(f"完整响应=7/8={complete_response_pass_rate(7, 8):.2%}")
    print(f"单位有效结果成本={unit_effective_cost(12.0, 7):.6f}")
    low, high = wilson_interval(7, 10)
    print(f"Wilson 95% CI=[{low:.6f}, {high:.6f}]")

    print("\n== 13.13 教学 ROI ==")
    roi = roi_case()
    print(
        f"节省={roi['gross_saving']:.2f} 元，复核={roi['review_cost']:.2f} 元，"
        f"月度净收益={roi['net_monthly_benefit']:.2f} 元，简单回收期={roi['simple_payback_months']:.2f} 个月"
    )


if __name__ == "__main__":
    run_demo()
