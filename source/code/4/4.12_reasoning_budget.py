# -*- coding: utf-8 -*-
"""4.12 教学算例：公开思维链、隐藏推理 token 与测试时预算的费用。"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Price:
    input_per_million: float
    cached_input_per_million: float
    output_per_million: float


HYPOTHETICAL_PRICE = Price(2.0, 0.4, 8.0)


def request_cost(prompt_tokens, visible_output_tokens, reasoning_tokens, price, cached_input_tokens=0):
    """可见输出与隐藏推理是互斥明细，两者之和才是计费输出总数。"""
    values = (prompt_tokens, visible_output_tokens, reasoning_tokens, cached_input_tokens)
    if any(value < 0 for value in values):
        raise ValueError("token 数不能为负")
    if cached_input_tokens > prompt_tokens:
        raise ValueError("缓存输入不能超过总输入")
    ordinary_input = prompt_tokens - cached_input_tokens
    billed_output = visible_output_tokens + reasoning_tokens
    input_cost = (ordinary_input * price.input_per_million
                  + cached_input_tokens * price.cached_input_per_million) / 1_000_000
    output_cost = billed_output * price.output_per_million / 1_000_000
    return input_cost + output_cost


def quality_adjusted_cost(cost, success_rate):
    if not 0 < success_rate <= 1:
        raise ValueError("成功率必须在 (0,1] 内")
    return cost / success_rate


def main():
    price = HYPOTHETICAL_PRICE
    print("【假设价格，元/百万 token】")
    print(f"未缓存输入={price.input_per_million:g}，缓存输入={price.cached_input_per_million:g}，输出={price.output_per_million:g}")
    print("以下 token 数均为教学输入，不是任何真实接口的用量或当前报价。")
    print("方案 | 输入 | 可见输出 | 隐藏推理 | 单次费用 | 30题费用 | 假设成功率 | 每个成功结果")
    cases = [
        ("直接作答", 1200, 300, 0, 0.70),
        ("短推理", 1200, 300, 1500, 0.82),
        ("长推理", 1200, 300, 6000, 0.90),
    ]
    for name, prompt, visible, reasoning, success in cases:
        cost = request_cost(prompt, visible, reasoning, price)
        print(f"{name} | {prompt} | {visible} | {reasoning} | {cost:.6f} | {30 * cost:.4f} | {success:.0%} | {quality_adjusted_cost(cost, success):.6f}")
    direct = request_cost(1200, 300, 0, price)
    long = request_cost(1200, 300, 6000, price)
    print(f"长推理/直接作答费用={long / direct:.3f}；token 倍数={(1200 + 300 + 6000) / (1200 + 300):.3f}")
    cached = request_cost(1200, 300, 6000, price, cached_input_tokens=900)
    print(f"长推理且 900 输入 token 命中缓存：{cached:.6f} 元；比未命中省 {(1 - cached / long):.2%}")

    print("\n【固定推理 token 总量，不同可见输出与输入总量】")
    budget = 6000
    one_long = request_cost(1200, 300, budget, price)
    three_short = 3 * request_cost(1200, 200, budget // 3, price)
    print(f"一次 6000 推理 token：{one_long:.6f} 元")
    print(f"三次各 2000 推理 token、每次 200 可见输出：{three_short:.6f} 元")
    print("此例只说明预算分配会改变输入重复、输出与调用开销；没有模拟正确率、投票或验证器。")
    print("内部推理未逐 token 返回时，可见说明不能用来还原完整内部计算；计数以接口用量为准。")


if __name__ == "__main__":
    main()
