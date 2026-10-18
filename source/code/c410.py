# 模拟评测集：200 题，5 个能力类别各 40 题；每类里 20 题来自公开榜单同源、20 题是自己建的真实现场题
CATS = ["推理", "生成", "代码", "长文理解", "行业知识"]
N = 20                                   # 每个类别在每个口径下的题数

# (榜单同源答对数, 自建真实答对数) —— 榜单题偏学术与通用对话，真实题是客户自己的材料
MODELS = {
    "A 旗舰": dict(bench=[20, 19, 17, 19, 19], real=[20, 19, 16, 19, 16],
                   pin=8.0, pout=24.0, sec=9.8),
    "B 均衡": dict(bench=[18, 17, 17, 18, 18], real=[17, 16, 16, 19, 15],
                   pin=2.0, pout=8.0,  sec=7.0),
    "C 轻量": dict(bench=[18, 18, 17, 18, 17], real=[14, 14, 11, 17, 14],
                   pin=0.4, pout=1.25, sec=3.2),
}
IN_TOK, OUT_TOK, BUDGET = 1800, 320, 50_000    # 沿用 4.9 的请求画像和月预算

def acc(hits, n=N):
    return 100 * sum(hits) / (n * len(hits))

def unit_price(m):
    return (IN_TOK * m["pin"] + OUT_TOK * m["pout"]) / 1e6     # 元/请求

print(f"评测集 {N*2*len(CATS)} 题｜每类 {N*2} 题，榜单同源与自建真实各半\n")
print(f"{'模型':10s}{'总分':>8s}{'榜单同源':>10s}{'自建真实':>10s}{'虚高':>8s}{'单请求':>9s}{'延迟':>7s}{'5万预算可服务':>14s}")
for name, m in MODELS.items():
    b, r = acc(m["bench"]), acc(m["real"])
    total = 100 * (sum(m["bench"]) + sum(m["real"])) / (2 * N * len(CATS))
    up = unit_price(m)
    print(f"{name:10s}{total:6.1f}% {b:8.1f}% {r:8.1f}%  {b - r:+5.1f}p {up*1000:7.2f}厘 {m['sec']:5.1f}s {BUDGET/up:>12,.0f}")

print("\n按能力类别拆（只取自建真实题，每类 %d 题）：" % N)
print(f"{'模型':10s}" + "".join(f"{c:>10s}" for c in CATS))
for name, m in MODELS.items():
    print(f"{name:10s}" + "".join(f"{100*h/N:9.0f}%" for h in m["real"]))

FLAG = MODELS["A 旗舰"]
DROP_MAX, SAVE_MIN = 3.0, 2.0
print(f"\n判定规则：真实准确率掉幅 ≤ {DROP_MAX:.0f} 个点，且成本或延迟省 ≥ {SAVE_MIN:.0f} 倍，才值得把旗舰换下来。")
for name in ("B 均衡", "C 轻量"):
    m = MODELS[name]
    drop = acc(FLAG["real"]) - acc(m["real"])
    save_c = unit_price(FLAG) / unit_price(m)
    save_t = FLAG["sec"] / m["sec"]
    ok = drop <= DROP_MAX and max(save_c, save_t) >= SAVE_MIN
    print(f"  {name}: 真实掉 {drop:+.1f} 个点｜成本省 {save_c:.1f} 倍｜延迟省 {save_t:.1f} 倍 → {'换' if ok else '不换（掉点超阈值）'}")

print("\n同一条规则改用榜单同源分数来判断：")
for name in ("B 均衡", "C 轻量"):
    m = MODELS[name]
    dB = acc(FLAG["bench"]) - acc(m["bench"])
    dR = acc(FLAG["real"]) - acc(m["real"])
    print(f"  {name}: 榜单口径掉 {dB:+.1f} 个点，真实口径掉 {dR:+.1f} 个点 → 榜单把 {dR - dB:.1f} 个点的差距藏起来了")

print("\n最后一道约束是预算：月预算 5 万元，不同业务量下谁撑得住（括号内为该模型的自建真实准确率）")
print(f"{'月请求量':>14s}" + "".join(f"{n:>20s}" for n in ("A 旗舰", "B 均衡", "C 轻量")))
for req in (2_000_000, 8_000_000, 30_000_000):
    cells = []
    for name in ("A 旗舰", "B 均衡", "C 轻量"):
        m = MODELS[name]
        cost = req * unit_price(m)
        cells.append(f"{'√' if cost <= BUDGET else '×'} {cost:,.0f}元({acc(m['real']):.0f}%)")
    print(f"{req:>14,}" + "".join(f"{c:>20s}" for c in cells))
