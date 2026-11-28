# -*- coding: utf-8 -*-
"""4.15 教学算例：假设 token 价格、月账单、缓存敏感性与 TTFT/TPOT。"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Price:
    input_per_million: float
    cached_input_per_million: float
    output_per_million: float


HYPOTHETICAL_PRICE = Price(2.0, 0.4, 8.0)


def token_cost(input_tokens, output_tokens, price, cached_input_tokens=0):
    if min(input_tokens, output_tokens, cached_input_tokens) < 0:
        raise ValueError("token 数不能为负")
    if cached_input_tokens > input_tokens:
        raise ValueError("缓存输入不能超过总输入")
    input_cost = ((input_tokens - cached_input_tokens) * price.input_per_million
                  + cached_input_tokens * price.cached_input_per_million) / 1_000_000
    return input_cost + output_tokens * price.output_per_million / 1_000_000


def monthly_cost(requests_per_day, days, prompt_tokens, output_tokens, price, cache_hit_rate=0.0):
    if not 0 <= cache_hit_rate <= 1:
        raise ValueError("缓存命中率必须在 [0,1] 内")
    requests = requests_per_day * days
    input_tokens = requests * prompt_tokens
    billed_output = requests * output_tokens
    return token_cost(input_tokens, billed_output, price, input_tokens * cache_hit_rate)


def latency_example(prompt_tokens, output_tokens, prefill_tokens_per_second, decode_tokens_per_second):
    if min(prompt_tokens, output_tokens, prefill_tokens_per_second, decode_tokens_per_second) <= 0:
        raise ValueError("本例要求 token 数与处理速度都为正")
    # 首个输出由 prefill 的最后一个位置预测，其后只有 Nout-1 个间隔。
    ttft = prompt_tokens / prefill_tokens_per_second
    decode_seconds = (output_tokens - 1) / decode_tokens_per_second
    return ttft, decode_seconds, 1 / decode_tokens_per_second


def main():
    price = HYPOTHETICAL_PRICE
    print("【假设价格，单位：元/百万 token；不是任何供应商当前报价】")
    print(f"未缓存输入={price.input_per_million:g}，缓存输入={price.cached_input_per_million:g}，输出={price.output_per_million:g}")
    requests, days, prompt, output = 1000, 30, 1200, 300
    monthly_requests = requests * days
    monthly_input = monthly_requests * prompt
    monthly_output = monthly_requests * output
    print(f"每月请求={monthly_requests:,}；输入={monthly_input / 1e6:.1f}M token；输出={monthly_output / 1e6:.1f}M token")
    print("月费=未命中输入×输入价+命中输入×缓存价+输出×输出价；缓存命中率作用于总输入。")
    print("缓存命中率 | 输入费 | 输出费 | 月 token 费 | 相对零命中节省")
    baseline = monthly_cost(requests, days, prompt, output, price)
    output_cost = monthly_output * price.output_per_million / 1_000_000
    for hit_rate in (0.0, 0.2, 0.5, 0.8, 1.0):
        cost = monthly_cost(requests, days, prompt, output, price, hit_rate)
        input_part = monthly_input * ((1 - hit_rate) * price.input_per_million
                                      + hit_rate * price.cached_input_per_million) / 1_000_000
        print(f"{hit_rate:.0%} | 输入={input_part:.2f} | 输出={output_cost:.2f} | "
              f"月费={cost:.2f} | 节省={1 - cost / baseline:.2%}")
    input_at_twenty = monthly_input * ((1 - 0.2) * price.input_per_million + 0.2 * price.cached_input_per_million) / 1_000_000
    print(f"20% 命中拆账：输入={input_at_twenty:.2f}，输出={output_cost:.2f}，合计={input_at_twenty + output_cost:.2f}")
    batch_total = input_at_twenty + output_cost * 0.8
    print(f"假设输出价再打八折：月 token 费={batch_total:.2f}；能否享受取决于产品规则")

    ttft, decode_seconds, tpot = latency_example(prompt, output, 50_000, 100)
    print("\n【服务端理想处理时间，不含网络与排队】")
    print(f"prefill={prompt}/50000={ttft:.3f}s；decode=({output}-1)/100={decode_seconds:.2f}s；TPOT≈{tpot * 1000:.1f}ms/token")
    print(f"本例串行理想处理时间={ttft + decode_seconds:.3f}s；不含网络、排队、检索与工具。")
    print("TTFT 是首个 token 延迟；TPOT 是输出阶段平均每 token 时间，二者都不是完整任务耗时。")
    print("真实 TTFT 还受排队、调度和网络影响；真实 TPOT 也会波动。")
    print("以上只是 token 账单；存储、流量、可观测性、失败重试、部署与运维均未计入。")


if __name__ == "__main__":
    main()
