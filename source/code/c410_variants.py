# -*- coding: utf-8 -*-
"""c410_variants.py —— 4.10 的「换个数自己走一遍」与「改哪会坏」实测脚本。

口径与 4.10 正文一致：5 类各 20 题（榜单同源 / 自建真实各半），
A 旗舰 8/24 元、B 均衡 2/8、C 轻量 0.4/1.25（元/百万 token），输入 1800 / 输出 320。
"""
CATS = ["推理", "生成", "代码", "长文理解", "行业知识"]
N = 20
MODELS = {
    "A 旗舰": dict(bench=[20, 19, 17, 19, 19], real=[20, 19, 16, 19, 16],
                   pin=8.0, pout=24.0, sec=9.8),
    "B 均衡": dict(bench=[18, 17, 17, 18, 18], real=[17, 16, 16, 19, 15],
                   pin=2.0, pout=8.0, sec=7.0),
    "C 轻量": dict(bench=[18, 18, 17, 18, 17], real=[14, 14, 11, 17, 14],
                   pin=0.4, pout=1.25, sec=3.2),
}
IN_TOK, OUT_TOK, BUDGET = 1800, 320, 50_000


def acc(hits, n=N):
    return 100 * sum(hits) / (n * len(hits))


def unit_price(m):
    return (IN_TOK * m["pin"] + OUT_TOK * m["pout"]) / 1e6


print('【对账】正文那张表先复现一遍')
print('固定次数模拟评估：每组命中数是手设计数，不是真实模型调用或统计实验。')
print(f"{'模型':<9}{'总分':>8}{'榜单':>8}{'真实-group':>8}{'虚高':>8}{'单请求':>9}{'5万预算':>12}")
for name, m in MODELS.items():
    b, r = acc(m["bench"]), acc(m["real"])
    total = 100 * (sum(m["bench"]) + sum(m["real"])) / (2 * N * len(CATS))
    up = unit_price(m)
    print(f'{name:<9}{total:7.1f}% {b:6.1f}% {r:6.1f}% {b - r:+6.1f}p {up * 1000:7.2f}厘 {BUDGET / up:>11,.0f}')

FLAG = MODELS["A 旗舰"]


def judge(name, drop_max, save_min, use_bench=False, logic='and'):
    m = MODELS[name]
    key = "bench" if use_bench else "real"
    drop = acc(FLAG[key]) - acc(m[key])
    save_c = unit_price(FLAG) / unit_price(m)
    save_t = FLAG["sec"] / m["sec"]
    ok = (drop <= drop_max and max(save_c, save_t) >= save_min) if logic == 'and' \
        else (drop <= drop_max or max(save_c, save_t) >= save_min)
    return drop, save_c, save_t, ok


# ────────────────────────── 换个数 ──────────────────────────
print('\n【换个数 1】掉点阈值 DROP_MAX 从 1 拉到 8，"换不换"什么时候翻')
for dm in (1.0, 3.0, 5.0, 6.0, 6.5, 7.0, 8.0):
    row = []
    for name in ("B 均衡", "C 轻量"):
        drop, sc, st, ok = judge(name, dm, 2.0)
        row.append(f'{name}{"换" if ok else "不换"}')
    print(f'  阈值 {dm:>4.1f} 点：' + '｜'.join(row))

print('\n【换个数 1b】正文标题那句"两种口径给出相反结论"在什么条件下才成立')
print(f"  {'阈值':>6}{'B 真实口径':>12}{'B 榜单口径':>12}{'C 真实口径':>12}{'C 榜单口径':>12}{'是否相反':>10}")
for dm in (3.0, 6.0, 6.5, 7.0, 20.0):
    cells, flip = [], False
    for name in ("B 均衡", "C 轻量"):
        a = '换' if judge(name, dm, 2.0, use_bench=False)[3] else '不换'
        b = '换' if judge(name, dm, 2.0, use_bench=True)[3] else '不换'
        cells += [a, b]
        if a != b:
            flip = True
    print(f'  {dm:>6.1f}' + ''.join(f'{c:>12}' for c in cells) + f'{"是" if flip else "否":>10}')

print('\n【换个数 2】榜单同源题占比从 50% 改成 20% / 80%，"虚高"那一列怎么变')
for bench_share in (0.2, 0.5, 0.8):
    line = []
    for name, m in MODELS.items():
        w = bench_share
        total = w * acc(m["bench"]) + (1 - w) * acc(m["real"])
        line.append(f'{name}={total:.1f}%（虚高 {acc(m["bench"]) - acc(m["real"]):+.1f}p）')
    print(f'  榜单占 {bench_share:.0%}：' + '  '.join(line))

print('\n【换个数 3】月预算 2 万 / 5 万 / 20 万，谁撑得住（月 800 万请求）')
for budget in (20_000, 50_000, 200_000):
    line = []
    for name, m in MODELS.items():
        need = 8_000_000 * unit_price(m)
        line.append(f'{name}{"够" if need <= budget else "不够"}（需 {need / 10000:.1f} 万）')
    print(f'  预算 {budget / 10000:.0f} 万：' + '  '.join(line))

# ────────────────────────── 改哪会坏 ──────────────────────────
print('\n【改哪会坏 1】判定规则的 and 写成 or（只要省钱就换，不管掉多少点）')
for name in ("B 均衡", "C 轻量"):
    for logic in ('and', 'or'):
        drop, sc, st, ok = judge(name, 3.0, 2.0, logic=logic)
        print(f'  {name} logic={logic:<4}：掉 {drop:+.1f} 点｜省 {sc:.1f}×/{st:.1f}× → {"换" if ok else "不换"}')

print('\n【改哪会坏 2】拿榜单同源分数当真实分数报（正文那条反向结论的量化）')
for name in ("B 均衡", "C 轻量"):
    for use_bench in (False, True):
        drop, sc, st, ok = judge(name, 3.0, 2.0, use_bench=use_bench)
        print(f'  {name} {"榜单口径" if use_bench else "真实口径"}：掉 {drop:+.1f} 点'
              f' → {"换" if ok else "不换"}')

print('\n【改哪会坏 3】类别题数不等时，直接平均各类百分比（等权）而不是按题数加权')
uneven = [10, 20, 30, 20, 20]                      # 每类题数不同
hits = {"A 旗舰": [10, 19, 28, 19, 16], "B 均衡": [8, 16, 27, 19, 15]}
for name, h in hits.items():
    weighted = 100 * sum(h) / sum(uneven)
    equal = sum(100 * hh / nn for hh, nn in zip(h, uneven)) / len(uneven)
    print(f'  {name}：按题数加权 {weighted:.2f}%｜各类等权平均 {equal:.2f}%｜差 {equal - weighted:+.2f} 个点')
print('  → 等权平均把 30 题的"代码"和 10 题的"推理"当成一样重，小类别被抬了权重。')
