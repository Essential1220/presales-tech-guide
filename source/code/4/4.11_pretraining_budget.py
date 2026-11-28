# -*- coding: utf-8 -*-
"""4.11 教学算例：6ND、固定预算、精确/近似去重与数据配比。"""
import hashlib
import math
import unicodedata
from collections import Counter


def training_budget(parameters, tokens):
    """返回主体训练 FLOPs；N、D 必须使用同一估算口径。"""
    if parameters <= 0 or tokens <= 0:
        raise ValueError("parameters 和 tokens 必须为正")
    return 6 * parameters * tokens


def gpu_time(flops, gpu_count, peak_flops_per_gpu, utilization):
    """按模型 FLOPs 利用率（MFU）估计时间；损耗已折入利用率，不重复扣除。"""
    if min(flops, gpu_count, peak_flops_per_gpu, utilization) <= 0 or utilization > 1:
        raise ValueError("运算量、卡数、峰值算力必须为正，利用率须在 (0,1] 内")
    return flops / (gpu_count * peak_flops_per_gpu * utilization)


def normalize_exact(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return "".join(ch for ch in text if ch.isalnum())


def shingles(text, size=3):
    text = normalize_exact(text)
    return {text[i:i + size] for i in range(max(0, len(text) - size + 1))}


def jaccard(left, right):
    union = left | right
    return len(left & right) / len(union) if union else 1.0


def minhash_signature(shingle_set, seeds=16):
    if seeds < 1:
        raise ValueError("seeds 必须为正")
    if not shingle_set:
        raise ValueError("shingle 集合不能为空")
    return tuple(
        min(int.from_bytes(hashlib.blake2b(f"{seed}:{item}".encode("utf-8"),
                                         digest_size=8).digest(), "big")
            for item in shingle_set)
        for seed in range(seeds)
    )


def minhash_similarity(left, right, seeds=16):
    a, b = minhash_signature(left, seeds), minhash_signature(right, seeds)
    return sum(x == y for x, y in zip(a, b)) / seeds


def exact_hash(text):
    return hashlib.sha256(normalize_exact(text).encode("utf-8")).hexdigest()


def quality_flag(text):
    """Deliberately narrow teaching rules; not a learned quality classifier."""
    normalized = normalize_exact(text)
    if len(normalized) < 8:
        return False, "too_short"
    if len(normalized) >= 12 and len(normalized) % 4 == 0:
        unit = normalized[:4]
        if normalized == unit * (len(normalized) // 4):
            return False, "repeated_template"
    counts = Counter(normalized)
    _, count = counts.most_common(1)[0]
    if count / len(normalized) > 0.6:
        return False, "skewed_characters"
    return True, "pass_teaching_rules"


def mixture_rows(total_tokens, weights):
    if any(weight < 0 for weight in weights) or not math.isclose(sum(weights), 1.0):
        raise ValueError("权重必须非负且和为 1")
    return [total_tokens * weight for weight in weights]


def main():
    n = 7_000_000_000
    tokens_per_parameter = 20
    d = n * tokens_per_parameter
    c = training_budget(n, d)
    doubled_n = 2 * n
    fixed_d = c / (6 * doubled_n)
    seconds = gpu_time(c, 1024, 100e12, 0.4)
    print("【主体训练预算】")
    print(f"N={n:,}，D={d:,}（{d / 1e9:.0f}B token），D/N={tokens_per_parameter}")
    print(f"C=6ND={c:.3e} FLOPs")
    print(f"固定 C，N 扩大到 {doubled_n:,} 后 D={fixed_d:,.0f}（{fixed_d / 1e9:.0f}B token）")
    print(f"假设 1024 张卡、每张峰值 100 TFLOP/s、持续利用率 40%：")
    print(f"有效算力={1024 * 100e12 * 0.4:.3e} FLOP/s，理想主体时间={seconds:,.3f} s={seconds / 86400:.4f} 天")
    print("20 token/参数只是沿用 Chinchilla 量级的教学代入，不是通用最优比；时间不是工程工期。")
    print(f"Chinchilla 论文算例：70B 参数、1.4T token，D/N={1_400_000_000_000 / 70_000_000_000:g}")

    print("\n【精确与近似去重】")
    a = "Ａ合同　金额：1,000 元。"
    b = "A合同金额1000元"
    print(f"规范化精确样例：{normalize_exact(a)!r} == {normalize_exact(b)!r} -> {normalize_exact(a) == normalize_exact(b)}")
    near_a = "合同金额为1000元"
    near_b = "合同金额为10000元"
    sa, sb = shingles(near_a), shingles(near_b)
    print(f"字符三元组：A={len(sa)}，B={len(sb)}，交集={len(sa & sb)}，并集={len(sa | sb)}")
    print(f"Jaccard={len(sa & sb)}/{len(sa | sb)}={jaccard(sa, sb):.6f}")
    print("金额改变后相似度仍可很高，所以近重复候选必须核对关键字段，不能自动删除。")
    near_c = "合同金额为1000元整"
    sc = shingles(near_c)
    print(f"近似样例 C={near_c!r}；A/C 交集={len(sa & sc)}，并集={len(sa | sc)}，"
          f"Jaccard={jaccard(sa, sc):.6f}；16 个哈希分量的 MinHash 估计={minhash_similarity(sa, sc):.6f}")
    print("MinHash 用来找候选，估计值不等于精确 Jaccard，也不等于语义相同。")

    print("\n【质量规则与污染候选】")
    for sample in ("本合同自公布之日起施行。", "限时优惠限时优惠限时优惠", "报销限额为1000元"):
        print(f"质量规则：{sample!r} -> {quality_flag(sample)}")
    train_sample = "制度：报销需在30日内提交。"
    eval_sample = "制度：报销需在30日内提交。"
    print("训练/评测规范化哈希相同:", exact_hash(train_sample) == exact_hash(eval_sample))
    print("哈希相同只确认文本重合；是否构成污染还要查来源、版本和采集流程。")

    print("\n【数据配比账本】")
    names = ["通用网页", "书籍百科", "代码", "中文语料", "行业专业"]
    weights = [0.40, 0.20, 0.20, 0.20, 0.0]
    amounts = mixture_rows(200_000_000_000, weights)
    for name, weight, amount in zip(names, weights, amounts):
        print(f"{name}: 权重={weight:.2f}，token={amount / 1e9:.0f}B")
    adjusted = mixture_rows(200_000_000_000, [0.30, 0.15, 0.25, 0.20, 0.10])
    print(f"调整后行业专业={adjusted[-1] / 1e9:.0f}B；总暴露量={sum(adjusted) / 1e9:.0f}B")
    print("来源权重为零只表示没有从该来源直接抽样，不表示模型没有跨来源同类知识。")


if __name__ == "__main__":
    main()
