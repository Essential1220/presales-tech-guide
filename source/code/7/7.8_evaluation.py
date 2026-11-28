"""Hand-built pairwise win-rate arithmetic and evaluator counterexamples."""
import math


HOTEL = {"一线城市每晚限额": 500, "其他城市每晚限额": 350}


def validate_counts(*counts):
    if any(type(count) is not int or count < 0 for count in counts):
        raise ValueError("counts must be nonnegative integers, not booleans")


def wilson_interval(successes, trials, z=1.959963984540054):
    validate_counts(successes, trials)
    if trials <= 0 or not 0 <= successes <= trials or not math.isfinite(z) or z <= 0:
        raise ValueError("invalid counts or confidence multiplier")
    p = successes / trials
    denominator = 1.0 + z * z / trials
    center = (p + z * z / (2 * trials)) / denominator
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denominator
    return center - half, center + half


def pairwise_summary(tuned_wins, base_wins, ties):
    validate_counts(tuned_wins, base_wins, ties)
    total = tuned_wins + base_wins + ties
    decisive = tuned_wins + base_wins
    if decisive == 0:
        raise ValueError("no decisive comparisons")
    low, high = wilson_interval(tuned_wins, decisive)
    return {
        "total": total,
        "decisive_win_rate": tuned_wins / decisive,
        "half_tie_score": (tuned_wins + 0.5 * ties) / total,
        "wins_over_all": tuned_wins / total,
        "decisive_trials": decisive,
        "wilson_95": (low, high),
    }


def half_tie_summary(tuned_wins, base_wins, ties, z=1.959963984540054):
    """Normal-approximation CI for mean scores in {0, .5, 1}, not a binomial CI."""
    validate_counts(tuned_wins, base_wins, ties)
    total = tuned_wins + base_wins + ties
    if total == 0 or not math.isfinite(z) or z <= 0:
        raise ValueError("need observations and a finite positive confidence multiplier")
    mean = (tuned_wins + 0.5 * ties) / total
    # A centered sum avoids subtracting nearly equal large second moments.
    sum_squared = (tuned_wins * (1 - mean) ** 2 + base_wins * mean ** 2
                   + ties * (0.5 - mean) ** 2)
    variance = sum_squared / (total - 1) if total > 1 else None
    standard_error = math.sqrt(variance / total) if variance is not None else None
    interval = ((max(0.0, mean - z * standard_error), min(1.0, mean + z * standard_error))
                if standard_error is not None else None)
    return {"total": total, "half_tie_score": mean, "sample_variance": variance,
            "standard_error": standard_error, "normal_95": interval}


def keyword_hit(answer, keywords):
    return any(keyword in answer for keyword in keywords)


def strict_field_match(expected, actual):
    return (expected.keys() == actual.keys()
            and all(type(actual[key]) is type(value) and actual[key] == value
                    for key, value in expected.items()))


def evaluator_examples():
    return [
        ("数字子串", "一线5000元，其他3500元。", {"一线城市每晚限额": 5000, "其他城市每晚限额": 3500}),
        ("缺少条件", "住宿500元或350元。", {"金额一": 500, "金额二": 350}),
        ("完整数值", "一线500元，其他350元。", dict(HOTEL)),
    ]


def evaluator_summary():
    rows = evaluator_examples()
    keyword_count = sum(keyword_hit(answer, ("500", "350")) for _, answer, _ in rows)
    strict_count = sum(strict_field_match(HOTEL, fields) for _, _, fields in rows)
    return keyword_count, strict_count, len(rows)


def main():
    summary = pairwise_summary(70, 50, 80)
    print("Constructed paired evaluation: tuned wins=70, base wins=50, ties=80; total=200")
    print(f"decisive-only win rate=70/(70+50)={summary['decisive_win_rate']:.6f} "
          f"({100 * summary['decisive_win_rate']:.2f}%)")
    print(f"half-tie score=(70+0.5*80)/200={summary['half_tie_score']:.6f} "
          f"({100 * summary['half_tie_score']:.2f}%)")
    print(f"wins/all=70/200={summary['wins_over_all']:.6f}; this is not the decisive win rate")
    low, high = summary["wilson_95"]
    print(f"Wilson 95% interval for 70/120 decisive wins: [{low:.6f}, {high:.6f}]")
    half_ties = half_tie_summary(70, 50, 80)
    low_half, high_half = half_ties['normal_95']
    print(f"Half-tie sample variance={half_ties['sample_variance']:.9f}; "
          f"standard error={half_ties['standard_error']:.9f}; "
          f"normal 95% interval=[{low_half:.6f}, {high_half:.6f}]")
    print(f"All ties: half-tie mean={half_tie_summary(0, 0, 10)['half_tie_score']}; "
          "decisive-only win rate remains undefined")
    keyword_count, strict_count, total = evaluator_summary()
    print(f"Handwritten evaluator cases: keyword hit={keyword_count}/{total}; "
          f"complete field match={strict_count}/{total}")
    print("These are teaching tallies, not real model benchmarks; fields are supplied by hand.")


if __name__ == "__main__":
    main()
