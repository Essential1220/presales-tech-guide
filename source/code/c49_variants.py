# -*- coding: utf-8 -*-
"""c49_variants.py —— 4.9 的「改哪会坏」实测脚本（4.9 已有换个数）。

口径与 4.9 正文一致：输入 1800 / 输出 320 token，API 输入 2 元、输出 8 元每百万，
单卡月租 6000 元、自建固定成本 20000 元每月，TPOT 0.020s、continuous batching 32 路。
"""
import math

IN_TOK, OUT_TOK = 1800, 320
API_IN, API_OUT = 2 / 1e6, 8 / 1e6
CARD_MONTH, FIXED_MONTH = 6000, 20000
TPOT, CONC = 0.020, 32
SECONDS_MONTH = 60 * 60 * 24 * 30
api_unit = IN_TOK * API_IN + OUT_TOK * API_OUT


def cap_of(tpot=TPOT, out_tok=OUT_TOK, conc=CONC):
    return conc / (out_tok * tpot) * SECONDS_MONTH


def breakeven(util, cap, fixed=FIXED_MONTH, card=CARD_MONTH, unit=api_unit):
    """自建开始比 API 便宜的最小月请求量"""
    for n in range(1, 400):
        cand = (n * card + fixed) / unit
        if cand <= cap * util * n and cand > (n - 1) * cap * util:
            return cand, n
    return None, None


print('【对账】正文的四个基线数先复现一遍')
cap = cap_of()
print(f"  单卡满载月容量 {cap:,.0f} 请求｜API 单请求 {api_unit * 1000:.2f} 厘"
      f"｜自建满载单请求 {CARD_MONTH / cap * 1000:.2f} 厘｜比值 {api_unit / (CARD_MONTH / cap):.0f} 倍")
for util in (1.0, 0.6, 0.3, 0.15):
    req, n = breakeven(util, cap)
    print(f"  利用率 {util:>4.0%}：盈亏平衡 {req:>12,.0f} 请求/月 → {n} 张卡")

# ────────────────────────── 改哪会坏 ──────────────────────────
print('\n【改哪会坏 1】漏算自建固定成本（只算卡，不算运维人力 20000/月）')
for util in (1.0, 0.6):
    req, n = breakeven(util, cap)
    req0, n0 = breakeven(util, cap, fixed=0)
    print(f'  利用率 {util:>4.0%}：含固定成本 {req:>12,.0f} 请求（{n} 卡）'
          f'｜漏算后 {req0:>12,.0f} 请求（{n0} 卡）｜低估 {(1 - req0 / req) * 100:.1f}%')

print('\n【改哪会坏 2】把利用率当 100% 报出去（真实在 60%/30%）')
for util in (1.0, 0.6, 0.3, 0.15):
    req, n = breakeven(util, cap)
    print(f'  真实利用率 {util:>4.0%}：盈亏平衡 {req:>12,.0f} 请求/月'
          + ('' if util == 1.0 else f'｜若按 100% 报就是 {breakeven(1.0, cap)[0]:>12,.0f}，'
                                   f'差 {(req / breakeven(1.0, cap)[0] - 1) * 100:+.0f}%'))

print('\n【改哪会坏 3】吞吐公式把输出 token 数写成输入 token 数（320 → 1800）')
cap_bad = cap_of(out_tok=IN_TOK)
print(f'  正确单卡容量 {cap:,.0f} 请求/月｜写成 1800 token {cap_bad:,.0f} 请求/月'
      f'｜低估为原容量的 1/{cap / cap_bad:.3f}')
req, n = breakeven(0.6, cap)
reqb, nb = breakeven(0.6, cap_bad)
print(f'  利用率 60% 盈亏平衡：正确 {req:,.0f} 请求｜坏写法 {reqb:,.0f} 请求'
      f'｜{"" if reqb < req else "反向偏差 "}{(reqb / req - 1) * 100:+.1f}%')

print('\n【改哪会坏 4】单价单位混用：把"厘"当"元"（1000 倍）')
print(f'  API 单请求：正确 {api_unit:.5f} 元 = {api_unit * 1000:.2f} 厘')
for req in (500_000, 5_000_000):
    right = req * api_unit
    wrong = req * api_unit * 1000
    print(f'  月 {req:>9,} 请求的 API 账单：正确 {right:>12,.0f} 元｜单位混用 {wrong:>15,.0f} 元')
