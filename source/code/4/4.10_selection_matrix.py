"""Toy model-selection matrix with explicit gates and TCO bookkeeping.

All case counts, timings, costs and scores are teaching inputs. No model, API,
hardware benchmark or market price is used.
"""
from fractions import Fraction


WEIGHTS = {
    "quality": Fraction(35, 100),
    "latency": Fraction(20, 100),
    "security": Fraction(25, 100),
    "operability": Fraction(10, 100),
    "tco": Fraction(10, 100),
}
DIMENSIONS = tuple(WEIGHTS)
HORIZON_MONTHS = 36
MONTHLY_REQUESTS = 100000
DEVELOPMENT_CASES = 20
HOLDOUT_CASES = 40
CATEGORY_SIZE = 8
CATEGORIES = 5

CANDIDATES = {
    "A": {
        "correct_by_category": (7, 7, 7, 7, 6),
        "p95_seconds": 1.8,
        "security_passed": 18,
        "security_total": 20,
        "operability_passed": 7,
        "operability_total": 8,
        "setup_cost": 120000,
        "monthly_inference": 30000,
        "monthly_operations": 10000,
        "monthly_evaluation": 2000,
        "exit_cost": 20000,
    },
    "B": {
        "correct_by_category": (8, 7, 7, 7, 7),
        "p95_seconds": 1.5,
        "security_passed": 16,
        "security_total": 20,
        "operability_passed": 6,
        "operability_total": 8,
        "setup_cost": 60000,
        "monthly_inference": 18000,
        "monthly_operations": 4000,
        "monthly_evaluation": 1000,
        "exit_cost": 10000,
    },
    "C": {
        "correct_by_category": (6, 6, 6, 6, 6),
        "p95_seconds": 1.2,
        "security_passed": 12,
        "security_total": 20,
        "operability_passed": 8,
        "operability_total": 8,
        "setup_cost": 30000,
        "monthly_inference": 9000,
        "monthly_operations": 8000,
        "monthly_evaluation": 500,
        "exit_cost": 5000,
    },
}


def quality_score(correct, total):
    rate = Fraction(correct, total)
    if rate >= Fraction(90, 100):
        return 5
    if rate >= Fraction(80, 100):
        return 4
    if rate >= Fraction(70, 100):
        return 3
    if rate >= Fraction(60, 100):
        return 2
    return 1


def latency_score(p95_seconds):
    if p95_seconds <= 1.3:
        return 5
    if p95_seconds <= 1.6:
        return 4
    if p95_seconds <= 2.0:
        return 3
    if p95_seconds <= 3.0:
        return 2
    return 1


def security_score(passed, total):
    rate = Fraction(passed, total)
    if rate >= Fraction(90, 100):
        return 5
    if rate >= Fraction(80, 100):
        return 4
    if rate >= Fraction(70, 100):
        return 3
    if rate >= Fraction(60, 100):
        return 2
    return 1


def operability_score(passed, total):
    if passed >= 8:
        return 5
    if passed == 7:
        return 4
    if passed == 6:
        return 3
    if passed == 5:
        return 2
    return 1


def tco(candidate):
    monthly = (candidate["monthly_inference"] + candidate["monthly_operations"]
               + candidate["monthly_evaluation"])
    return candidate["setup_cost"] + HORIZON_MONTHS * monthly + candidate["exit_cost"]


def tco_per_request(candidate):
    return Fraction(tco(candidate), HORIZON_MONTHS * MONTHLY_REQUESTS)


def tco_score(cost_per_request):
    if cost_per_request <= Fraction(20, 100):
        return 5
    if cost_per_request <= Fraction(30, 100):
        return 4
    if cost_per_request <= Fraction(40, 100):
        return 3
    if cost_per_request <= Fraction(50, 100):
        return 2
    return 1


def evaluate(name):
    candidate = CANDIDATES[name]
    correct = sum(candidate["correct_by_category"])
    cost = tco(candidate)
    unit_cost = tco_per_request(candidate)
    scores = {
        "quality": quality_score(correct, HOLDOUT_CASES),
        "latency": latency_score(candidate["p95_seconds"]),
        "security": security_score(candidate["security_passed"], candidate["security_total"]),
        "operability": operability_score(candidate["operability_passed"],
                                          candidate["operability_total"]),
        "tco": tco_score(unit_cost),
    }
    weighted = sum(Fraction(scores[key]) * WEIGHTS[key] for key in DIMENSIONS)
    gates = {
        "quality": Fraction(correct, HOLDOUT_CASES) >= Fraction(80, 100),
        "latency": candidate["p95_seconds"] <= 2.0,
        "security": Fraction(candidate["security_passed"],
                             candidate["security_total"]) >= Fraction(80, 100),
    }
    return {
        "correct": correct,
        "quality_rate": Fraction(correct, HOLDOUT_CASES),
        "tco": cost,
        "unit_cost": unit_cost,
        "scores": scores,
        "weighted": weighted,
        "gates": gates,
        "eligible": all(gates.values()),
    }


def weighted_components(result):
    return {key: Fraction(result["scores"][key]) * WEIGHTS[key] for key in DIMENSIONS}


def pct(value):
    return f"{float(value) * 100:.2f}%"


def main():
    assert sum(WEIGHTS.values()) == 1
    assert CATEGORIES * CATEGORY_SIZE == HOLDOUT_CASES
    print("教学设定：开发集 20 题；留出集 40 题 = 5 类 × 每类 8 题。")
    print("权重:", {key: pct(value) for key, value in WEIGHTS.items()}, "合计 100%")
    print("考察期 36 个月；每月 100000 请求；成本使用教学单位，不是报价。")
    for name in CANDIDATES:
        result = evaluate(name)
        candidate = CANDIDATES[name]
        print(f"候选 {name}: 正确 {result['correct']}/{HOLDOUT_CASES} "
              f"= {pct(result['quality_rate'])}；p95={candidate['p95_seconds']} 秒；"
              f"安全 {candidate['security_passed']}/{candidate['security_total']}；"
              f"运维 {candidate['operability_passed']}/{candidate['operability_total']}")
        print("  分项 1-5 分:", result["scores"])
        print("  加权贡献:", {key: float(value) for key, value in weighted_components(result).items()})
        monthly = (candidate["monthly_inference"] + candidate["monthly_operations"]
                   + candidate["monthly_evaluation"])
        print(f"  TCO 拆账={candidate['setup_cost']}+{HORIZON_MONTHS}×{monthly}"
              f"+{candidate['exit_cost']}={result['tco']}")
        print(f"  TCO={result['tco']}；每请求={float(result['unit_cost']):.6f}；"
              f"加权总分={float(result['weighted']):.2f}；硬门槛={result['gates']}；"
              f"可进入排名={result['eligible']}")
    eligible = [name for name in CANDIDATES if evaluate(name)["eligible"]]
    winner = max(eligible, key=lambda name: evaluate(name)["weighted"])
    print("硬门槛先筛选，再按加权分排名；教学候选胜者:", winner)


if __name__ == "__main__":
    main()
