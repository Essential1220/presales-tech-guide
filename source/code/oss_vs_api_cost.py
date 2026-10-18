# -*- coding: utf-8 -*-
"""4.9 开源 vs 闭源：长期成本账与盈亏平衡点（阶梯容量模型）"""
import math

# ── 需求口径：同一个私域问答场景 ──
tok_in, tok_out = 1800, 320                       # 平均每次请求输入 / 输出 token
price_in, price_out = 2.0 / 1e6, 8.0 / 1e6        # 闭源 API 单价（元 / token）
api_per_req = tok_in * price_in + tok_out * price_out

# ── 自建口径：单卡服务 7B 模型（用 4.4 的 decode 账推吞吐）──
tpot, concurrency = 0.020, 32                     # 每 token 20ms；continuous batching 稳定并发 32
sec_per_req = tok_out * tpot
hours = 3600 * 24 * 30
card_month_full = concurrency / sec_per_req * hours      # 单卡满载月容量（请求数）
rent, ops = 6000, 20000                            # 单卡月租、部署固定成本（运维+人力折算）


def own_cost(v, util=1.0):
    """月请求量 v → 自建月成本（卡按月租，容量内边际为 0，超容量跳档）"""
    cap = card_month_full * util
    cards = max(1, math.ceil(v / cap))
    return cards * rent + ops, cards


print(f"单请求输出 {sec_per_req:.2f}s｜{concurrency} 路并发 → 单卡 {concurrency/sec_per_req:.1f} req/s")
print(f"单卡满载月容量 {card_month_full:,.0f} 请求")
print(f"API 单请求 {api_per_req*1000:.2f} 厘（输入 {tok_in*price_in*1000:.2f} + 输出 {tok_out*price_out*1000:.2f}）")
print(f"自建单请求极限（满载）{rent/card_month_full*1000:.2f} 厘 —— 和 API 单价之比 {(api_per_req)/(rent/card_month_full):.0f} 倍\n")

print(f"{'月请求量':>12} {'卡数':>4} {'自建':>10} {'API':>10} {'自建单请求':>11} {'谁便宜':>7}")
for v in (50_000, 500_000, 4_220_000, 5_000_000, 12_960_000, 30_000_000):
    oc, cards = own_cost(v)
    ac = v * api_per_req
    print(f"{v:>12,} {cards:>4} {oc:>10,.0f} {ac:>10,.0f} {oc/v*1000:>10.2f}厘 {'自建' if oc < ac else 'API':>7}")


def crossover(util=1.0):
    lo, hi = 1_000, 400_000_000
    for _ in range(200):
        mid = (lo + hi) / 2
        oc, _ = own_cost(mid, util)
        if oc <= mid * api_per_req:
            hi = mid
        else:
            lo = mid
    return hi


print("\n盈亏平衡点（自建开始比 API 便宜的月请求量）：")
for util in (1.0, 0.6, 0.3, 0.15):
    v = crossover(util)
    oc, cards = own_cost(v, util)
    print(f"  利用率 {util:>4.0%}：{v:>12,.0f} 请求/月 → {cards} 张卡，月成本 {oc:,.0f} 元"
          f"（单请求 {oc/v*1000:.2f} 厘 vs API {api_per_req*1000:.2f} 厘）")

print("\n换个角度看同一件事——同样一张卡，业务量决定单请求成本：")
for v in (200_000, 2_000_000, 12_960_000):
    oc, cards = own_cost(v)
    print(f"  月 {v:>11,} 请求：{cards} 卡，单请求 {oc/v*1000:>7.2f} 厘"
          f"（是 API 的 {oc/v/api_per_req:>5.1f} 倍）")
