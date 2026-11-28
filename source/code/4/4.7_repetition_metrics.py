"""Deterministic decoding and repetition metrics; no language model is loaded."""
import math
import random
from collections import Counter


TOKENS = ("好", "的", "了", "啊")
LOGITS = (2.4, 1.8, 1.2, 0.6)
SHORT_TEXT = ("今", "天", "天", "气", "很", "好", "很", "好", "很", "好")


def softmax(logits, temperature=1.0):
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    scaled = [value / temperature for value in logits]
    peak = max(scaled)
    weights = [math.exp(value - peak) for value in scaled]
    total = sum(weights)
    return [value / total for value in weights]


def top_p_indices(probabilities, threshold):
    if not 0 < threshold <= 1:
        raise ValueError("top_p must be in (0, 1]")
    order = sorted(range(len(probabilities)), key=lambda i: probabilities[i], reverse=True)
    kept = []
    cumulative = 0.0
    for index in order:
        kept.append(index)
        cumulative += probabilities[index]
        if cumulative >= threshold:
            break
    return sorted(kept)


def sample_tokens(steps=16, temperature=1.0, threshold=0.9, seed=7):
    probabilities = softmax(LOGITS, temperature)
    kept = top_p_indices(probabilities, threshold)
    mass = sum(probabilities[index] for index in kept)
    normalized = [probabilities[index] / mass for index in kept]
    rng = random.Random(seed)
    return [TOKENS[index] for index in rng.choices(kept, weights=normalized, k=steps)]


def greedy_tokens(steps=12):
    index = max(range(len(LOGITS)), key=LOGITS.__getitem__)
    return [TOKENS[index]] * steps


def ngrams(tokens, n):
    if n < 1:
        raise ValueError("n must be positive")
    return [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def distinct_n(tokens, n):
    grams = ngrams(tokens, n)
    if not grams:
        return 0.0
    return len(set(grams)) / len(grams)


def repetition_rate(tokens, n):
    """无 n-gram 时约定为 0；此时比例不可估计，不能解释为高多样性。"""
    grams = ngrams(tokens, n)
    return 1.0 - len(set(grams)) / len(grams) if grams else 0.0


def sign_aware_penalty(logit, seen, penalty=1.2):
    if penalty <= 1:
        raise ValueError("this example requires penalty > 1")
    if not seen:
        return logit
    return logit / penalty if logit > 0 else logit * penalty


def main():
    greedy = greedy_tokens()
    sampled = sample_tokens()
    probabilities = softmax(LOGITS)
    kept = top_p_indices(probabilities, 0.9)
    print("固定 logits 玩具：每一步都使用同一组分数，没有前缀反馈、EOS 或训练。")
    print("logits:", LOGITS)
    print("T=1 概率:", [round(value, 6) for value in probabilities])
    print("top-p=0.9 保留:", [TOKENS[index] for index in kept],
          "累计概率:", round(sum(probabilities[index] for index in kept), 6))
    print("贪心 12 token:", "".join(greedy))
    print("采样 16 token（T=1, top-p=0.9, seed=7）:", "".join(sampled))
    for name, tokens in (("贪心", greedy), ("采样", sampled)):
        print(name, "token 数:", len(tokens),
              "distinct-1:", round(distinct_n(tokens, 1), 6),
              "distinct-2:", round(distinct_n(tokens, 2), 6),
              "bigram 重复率:", round(repetition_rate(tokens, 2), 6))
        print(name, "bigram 计数:", dict(Counter(ngrams(tokens, 2))))
    print("已出现的正 logit 2.4，penalty=1.2 后:", sign_aware_penalty(2.4, True))
    print("已出现的负 logit -1.2，penalty=1.2 后:", sign_aware_penalty(-1.2, True))
    print("若对负 logit 直接除以 1.2，会错误变成:", -1.2 / 1.2)

    print("\n短文本重复指标：", "".join(SHORT_TEXT))
    print("token 数:", len(SHORT_TEXT),
          "distinct-1:", round(distinct_n(SHORT_TEXT, 1), 6),
          "distinct-2:", round(distinct_n(SHORT_TEXT, 2), 6),
          "bigram 重复率:", round(repetition_rate(SHORT_TEXT, 2), 6))
    print("bigram 计数:", dict(Counter(ngrams(SHORT_TEXT, 2))))
    print("1-distinct-2 表示非首次出现的 bigram 占全部 bigram 的比例，不表示重复 token 占比。")


if __name__ == "__main__":
    main()
