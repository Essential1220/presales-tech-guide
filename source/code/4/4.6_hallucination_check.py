"""Small, deterministic grounding audit for the hallucination example.

The claim labels are manually annotated teaching data. This is not an NLI
model, a fact checker, or a measurement of any language model.
"""
from fractions import Fraction
import math


TRAINING_CUTOFF = "2025-12-31"
SOURCE_VERSION_DATE = "2026-05-08"

SOURCE = {
    "id": "S1",
    "title": "星河项目周报（2026 年 5 月 8 日版）",
    "sentences": [
        "星河项目于 2026 年 5 月 6 日启动。",
        "当前预算为 20 万元，已使用 8 万元。",
        "下一阶段为接口联调。",
    ],
}

BAD_ANSWER = (
    "星河项目于 2026 年 5 月 6 日启动[1]；目前预算 30 万元[1]，"
    "已使用 8 万元；下一阶段为上线[1]；项目由王工负责[1]。"
)

# relation: supports / contradicts / not_in_source
CLAIMS = [
    {"text": "2026 年 5 月 6 日启动", "supported": True, "cited": True,
     "relation": "supports", "evidence": "S1-1"},
    {"text": "目前预算 30 万元", "supported": False, "cited": True,
     "relation": "contradicts", "evidence": "S1-2"},
    {"text": "已使用 8 万元", "supported": True, "cited": False,
     "relation": "supports", "evidence": "S1-2"},
    {"text": "下一阶段为上线", "supported": False, "cited": True,
     "relation": "contradicts", "evidence": "S1-3"},
    {"text": "项目由王工负责", "supported": False, "cited": True,
     "relation": "not_in_source", "evidence": "S1"},
]


def grounding_metrics(claims):
    total = len(claims)
    if total == 0:
        raise ValueError("claims must not be empty")
    supported = sum(claim["supported"] for claim in claims)
    cited = [claim for claim in claims if claim["cited"]]
    supported_and_cited = sum(claim["supported"] for claim in cited)
    return {
        "total": total,
        "supported": supported,
        "unsupported": total - supported,
        "faithfulness": Fraction(supported, total),
        "unsupported_claim_rate": Fraction(total - supported, total),
        "citation_precision": (Fraction(supported_and_cited, len(cited))
                               if cited else None),
        # 召回率的分母是“有来源支持的主张”，不是全部主张。
        "citation_recall": (Fraction(supported_and_cited, supported)
                            if supported else None),
        # 引用覆盖率只描述有没有标引用，不能证明引用支持结论。
        "citation_coverage": Fraction(len(cited), total),
        "intrinsic": sum(claim["relation"] == "contradicts" for claim in claims),
        "extrinsic": sum(claim["relation"] == "not_in_source" for claim in claims),
    }


def strict_majority_probability(trials, success_probability):
    """Independent, identical binary trials; ties count as failure."""
    if not isinstance(trials, int) or trials < 1 or trials % 2 == 0:
        raise ValueError("trials must be a positive odd integer")
    if not 0 <= success_probability <= 1:
        raise ValueError("success_probability must be in [0, 1]")
    threshold = trials // 2 + 1
    return sum(
        math.comb(trials, k) * success_probability ** k
        * (1 - success_probability) ** (trials - k)
        for k in range(threshold, trials + 1)
    )


def percent(value):
    return f"{float(value) * 100:.2f}%"


def main():
    metrics = grounding_metrics(CLAIMS)
    print("人工标注的教学核查；不是自动事实检查器。")
    print(f"来源：{SOURCE['title']}")
    for index, sentence in enumerate(SOURCE["sentences"], start=1):
        print(f"S1-{index}: {sentence}")
    print(f"错答：{BAD_ANSWER}")
    print(f"原子主张总数: {metrics['total']}")
    print(f"有来源支持: {metrics['supported']}；无来源支持: {metrics['unsupported']}")
    print(f"内在幻觉（与来源矛盾）: {metrics['intrinsic']}")
    print(f"外在幻觉（来源未提及）: {metrics['extrinsic']}")
    print(f"忠实度: {metrics['faithfulness']} = {percent(metrics['faithfulness'])}")
    print(f"无支持主张率: {metrics['unsupported_claim_rate']} = "
          f"{percent(metrics['unsupported_claim_rate'])}")
    print(f"引用精确率: {metrics['citation_precision']} = "
          f"{percent(metrics['citation_precision'])}")
    print(f"引用召回率: {metrics['citation_recall']} = "
          f"{percent(metrics['citation_recall'])}")
    print(f"引用覆盖率: {metrics['citation_coverage']} = "
          f"{percent(metrics['citation_coverage'])}")
    print(f"教学设定的训练截止日: {TRAINING_CUTOFF}；检索资料版本日: {SOURCE_VERSION_DATE}")
    print("资料版本日晚于截止日，只有检索并核对版本后才补上了时效信息；截止日不是能力开关。")
    majority = strict_majority_probability(5, 0.6)
    print(f"独立同分布、每次正确率 0.6、5 次严格过半: {majority:.5f}")
    print("投票增加的是重复生成，不增加外部证据；共享错误不会因票数变多而消失。")


if __name__ == "__main__":
    main()
