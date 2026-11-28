"""1.9：区间、独立/配对比较、多重比较和同池头部业务指标；仅标准库。"""
import math


def wald_interval(hits, n, z=1.96):
    """单比例正态近似区间；小样本/极端比例宜改用 Wilson 等方法。"""
    if n <= 0 or not 0 <= hits <= n or z <= 0:
        raise ValueError("需要正样本量、合法命中数和正 z 刻度")
    p = hits / n
    half_width = z * math.sqrt(p * (1 - p) / n)
    return p - half_width, p + half_width


def required_sample_size(p, half_width, z=1.96):
    """给定预估比例，按单比例区间半宽向上取整；不是 A/B 功效分析。"""
    if not 0 < p < 1 or half_width <= 0 or z <= 0:
        raise ValueError("需要内部比例、正半宽和正 z 刻度")
    return math.ceil(z ** 2 * p * (1 - p) / half_width ** 2)


def approximate_ab_sample_size(p1, p2, z_alpha=1.96, z_power=0.84):
    """等样本量独立两组的简化正态功效估计，返回每组数量，不是事后检验。"""
    if not (0 < p1 < 1 and 0 < p2 < 1) or p1 == p2 or z_alpha <= 0 or z_power <= 0:
        raise ValueError("需要内部且不同的比例，以及正的正态刻度")
    pooled = (p1 + p2) / 2
    return math.ceil(2 * pooled * (1 - pooled) * (z_alpha + z_power) ** 2 / (p1 - p2) ** 2)


def ztest(p1, p2, n1, n2):
    """独立、同目标分布两组的 pooled 两比例检验，返回 z 和双侧 p。"""
    if n1 <= 0 or n2 <= 0 or not 0 <= p1 <= 1 or not 0 <= p2 <= 1:
        raise ValueError("需要正样本量及 [0, 1] 内的比例")
    pooled = (p1 * n1 + p2 * n2) / (n1 + n2)
    if not 0 < pooled < 1:
        raise ValueError("合并比例为 0 或 1 时，正态检验的标准误为零")
    pooled_se = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    z = (p1 - p2) / pooled_se
    # 不用 1-CDF：避免浮点相减把尚可表示的极小尾概率消成 0。
    return z, math.erfc(abs(z) / math.sqrt(2))


def mcnemar(b, c):
    """配对分歧表、不作连续性修正的 χ² 近似；分歧少宜用精确二项检验。"""
    if b < 0 or c < 0 or int(b) != b or int(c) != c:
        raise ValueError("分歧题数必须为非负整数")
    if b + c == 0:
        return 0.0, 1.0
    chi2 = (b - c) ** 2 / (b + c)
    # 自由度 1 的 χ² 右尾等于标准正态在 ±sqrt(χ²) 外的双尾。
    return chi2, math.erfc(math.sqrt(chi2 / 2))


def independent_exceedance_probability(k, threshold=2.0):
    """k 个独立标准正态误差中，至少一个单侧超过 threshold 的概率。"""
    if k < 0 or int(k) != k or not math.isfinite(threshold) or threshold < 0:
        raise ValueError("需要非负整数次数和有限非负阈值")
    single = 0.5 * math.erfc(threshold / math.sqrt(2))
    return -math.expm1(k * math.log1p(-single))


def head_metrics(total, total_positive, reviewed, head_positive):
    """同一交易池的头部精确率、召回率和 Lift；不从头部反推 KS。"""
    counts = (total, total_positive, reviewed, head_positive)
    if any(int(count) != count for count in counts):
        raise ValueError("交易笔数必须为整数")
    if not (0 < total_positive <= total and 0 < reviewed <= total
            and 0 <= head_positive <= min(total_positive, reviewed)):
        raise ValueError("需要正的交易池/欺诈数/复核量，以及合法头部欺诈数")
    if total_positive - head_positive > total - reviewed:
        raise ValueError("头部以外的欺诈数不能超过剩余交易数")
    base_rate = total_positive / total
    precision = head_positive / reviewed
    return {
        "base_rate": base_rate,
        "precision": precision,
        "recall": head_positive / total_positive,
        "lift": precision / base_rate,
    }


def main():
    print("① 单比例估计精度（独立抽样、正态近似）")
    lo, hi = wald_interval(820, 1000)
    print(f"  820/1000：95% Wald 区间 [{lo:.3f}, {hi:.3f}]，宽 {(hi-lo)*100:.1f} 个百分点")
    print("  这只描述自己的估计精度，不能凭对手点估计是否落入区间判输赢。")
    for half_width in (0.02, 0.01, 0.005):
        n = required_sample_size(0.82, half_width)
        print(f"  半宽 ±{half_width*100:.1f} 个点：至少 {n:,} 条（向上取整）")
    print("  半宽减半，样本量约乘 4；这不是 A/B 两组的功效计算。")

    print("\n② 独立、同目标分布两组：82% 对 80%，零差假设下用合并标准误")
    for n in (1000, 4000, 10000, 40000):
        z, p_value = ztest(0.82, 0.80, n, n)
        decision = "拒绝 H0" if p_value < 0.05 else "未拒绝 H0（不代表等效）"
        print(f"  各 {n:,} 条：z={z:.3f}，双侧 p={p_value:.6g}；α=0.05：{decision}")
    print("  p 是 H0 及抽样假设成立时出现至少如此极端结果的概率，不是 H0 为真的概率。")
    print(f"  预期82%对80%，双侧5%/约80%功效的简化估计：每组约 {approximate_ab_sample_size(.82, .80):,} 条。")
    print("  设计阶段的功效不等于某次观察到显著；相关请求不能直接按独立条目计数。")
    print("  显著不等于业务重要；两组分布不同也不能直接归因于模型。")

    print("\n③ 同一批题的配对比较：McNemar（不作连续性修正）")
    for b, c in ((30, 10), (210, 190)):
        chi2, p_value = mcnemar(b, c)
        print(f"  b={b}, c={c}：chi2={chi2:g}，p={p_value:.6g}")
    print("  同差 2 个点，分歧表不同，证据也不同；分歧少时宜用精确二项检验。")

    print("\n④ 多重比较：同水平模型、标准化误差近似正态且相互独立")
    for k in (2, 5, 20, 100):
        probability = independent_exceedance_probability(k)
        print(f"  {k:3} 个模型：至少一个单侧高出真实水平 2σ 的概率 {probability:.4f}")
    print("  0.37 不是‘最好模型有 37% 概率纯属运气’；同批测试题的误差常相关。")
    print("  Bonferroni 用 α/比较次数控制总体假阳性率，不要求比较独立；主要比较应预先指定。")

    print("\n⑤ 同一批 10,000 笔交易、360 笔欺诈：各复核最高分 1,000 笔（构造例）")
    for tag, caught in (("A", 140), ("B", 50)):
        metrics = head_metrics(10000, 360, 1000, caught)
        print(f"  {tag}：抓到 {caught} 笔，基准 {metrics['base_rate']:.1%}，"
              f"精确率 {metrics['precision']:.1%}，召回率 {metrics['recall']:.1%}，"
              f"Lift {metrics['lift']:.4f}")
    print("  同样复核量，A 多抓 90 笔；只有头部计数，不能反推出整条曲线的 KS。")


if __name__ == "__main__":
    main()
