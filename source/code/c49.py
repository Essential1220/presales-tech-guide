import math

IN_TOK, OUT_TOK = 1800, 320            # 平均一次请求的输入/输出 token
API_IN, API_OUT = 2 / 1e6, 8 / 1e6     # 元 / token
CARD_MONTH, FIXED_MONTH = 6000, 20000  # 单卡月租、自建固定成本（运维与人力折算）
TPOT, CONC = 0.020, 32                 # 每 token 20ms；continuous batching 稳定 32 路并发
SECONDS_MONTH = 60 * 60 * 24 * 30

req_s = CONC / (OUT_TOK * TPOT)                     # 单卡每秒能完成多少请求
cap = req_s * SECONDS_MONTH                         # 单卡满载月容量
api_unit = IN_TOK * API_IN + OUT_TOK * API_OUT      # API 单请求成本（元）
gpu_unit = CARD_MONTH / cap                         # 只算卡、满载时的单请求成本

print(f"单请求输出 {OUT_TOK*TPOT:.2f}s｜{CONC} 路并发 → 单卡 {req_s:.1f} req/s")
print(f"单卡满载月容量 {cap:,.0f} 请求")
print(f"API 单请求 {api_unit*1000:.2f} 厘（输入 {IN_TOK*API_IN*1000:.2f} + 输出 {OUT_TOK*API_OUT*1000:.2f}）")
print(f"自建单请求极限（满载）{gpu_unit*1000:.2f} 厘 —— 和 API 单价之比 {api_unit/gpu_unit:.0f} 倍")

def cards_for(req, util):
    return max(1, math.ceil(req / (cap * util)))

def self_cost(req, util):
    return cards_for(req, util) * CARD_MONTH + FIXED_MONTH

print("\n%12s %5s %10s %10s %10s %8s" % ("月请求量", "卡数", "自建", "API", "自建单请求", "谁便宜"))
for req in (50_000, 500_000, 4_220_000, 5_000_000, 12_960_000, 30_000_000):
    sc, ac = self_cost(req, 1.0), req * api_unit
    print("%12s %5d %10s %10s %9.2f厘 %8s"
          % (f"{req:,}", cards_for(req, 1.0), f"{sc:,.0f}", f"{ac:,.0f}", sc / req * 1000,
             "自建" if sc < ac else "API"))

print("\n盈亏平衡点（自建开始比 API 便宜的月请求量）：")
for util in (1.0, 0.6, 0.3, 0.15):
    req = None
    for n in range(1, 200):                       # n 张卡时自建成本能被 API 单价覆盖的最小请求量
        cand = (n * CARD_MONTH + FIXED_MONTH) / api_unit
        if cand <= cap * util * n and cand > (n - 1) * cap * util:
            req = cand; break
    print("  利用率 %3d%%：%10s 请求/月 → %d 张卡，月成本 %s 元（单请求 %.2f 厘 vs API %.2f 厘）"
          % (util * 100, f"{req:,.0f}", cards_for(req, util),
             f"{self_cost(req, util):,.0f}", self_cost(req, util) / req * 1000, api_unit * 1000))

print("\n换个角度看同一件事——同样一张卡，业务量决定单请求成本：")
for req in (200_000, 2_000_000, 12_960_000):
    unit = self_cost(req, 1.0) / req * 1000
    print("  月 %10s 请求：1 卡，单请求 %7.2f 厘（是 API 的 %5.1f 倍）"
          % (f"{req:,}", unit, unit / (api_unit * 1000)))
