# -*- coding: utf-8 -*-
"""4.10 一测：最小评测骨架 —— 一次跑批，多个口径切片（来源、类别、成本、延迟、预算容量）"""
import random

CATS = ['推理', '生成', '代码', '长文理解', '行业知识']
PER = 40                      # 每类 40 题，两种来源各 20 题
SRC = ['公开榜单同源', '自建业务真实']
cases = [{'cat': CATS[i // PER], 'src': SRC[i % 2]} for i in range(len(CATS) * PER)]

# 候选模型：能力画像 + 计价 + 延迟系数。leak = 榜单同源题被“训练时见过”抬高的百分点
models = {
    'A 旗舰': dict(acc={'推理': .92, '生成': .88, '代码': .90, '长文理解': .90, '行业知识': .85},
                   pin=8.0, pout=24.0, tok=(1800, 320), lat=1.4, leak=.05),
    'B 均衡': dict(acc={'推理': .82, '生成': .80, '代码': .78, '长文理解': .84, '行业知识': .80},
                   pin=2.0, pout=8.0, tok=(1800, 320), lat=1.0, leak=.08),
    'C 轻量': dict(acc={'推理': .68, '生成': .70, '代码': .60, '长文理解': .62, '行业知识': .66},
                   pin=0.5, pout=2.0, tok=(1200, 260), lat=0.55, leak=.22),
}


def run_batch(name, m):
    """跑一遍全部题，返回逐题对错；之后所有切片都从这一次结果算，口径自洽"""
    rng = random.Random(name)
    return [(c, rng.random() < min(0.99, m['acc'][c['cat']]
            + (m['leak'] if c['src'] == SRC[0] else 0))) for c in cases]


def acc(pairs, filt=lambda c: True):
    sub = [(c, ok) for c, ok in pairs if filt(c)]
    return sum(ok for _, ok in sub) / len(sub) if sub else 0.0


print(f"评测集 {len(cases)} 题｜每类 {PER} 题，榜单同源与自建真实各半\n")
print(f"{'模型':<7}{'总分':>7}{'榜单同源':>9}{'自建真实':>9}{'虚高':>8}"
      f"{'单请求':>8}{'延迟':>7}{'5万预算可服务':>14}")
R, batches = {}, {}
for name, m in models.items():
    pairs = run_batch(name, m)
    batches[name] = pairs
    a = acc(pairs)
    pub = acc(pairs, lambda c: c['src'] == SRC[0])
    real = acc(pairs, lambda c: c['src'] == SRC[1])
    ti, to = m['tok']
    cost = (ti * m['pin'] + to * m['pout']) / 1000        # 厘 / 请求
    lat = 0.6 * m['lat'] + to * 0.02 * m['lat']            # TTFT + 全部 decode
    R[name] = dict(all=a, pub=pub, real=real, cost=cost, lat=lat, vol=50000 / (cost / 1000))
    r = R[name]
    print(f"{name:<7}{a*100:>6.1f}%{pub*100:>8.1f}%{real*100:>8.1f}%"
          f"{(pub-real)*100:>+7.1f}p{cost:>7.2f}厘{lat:>6.1f}s{r['vol']:>14,.0f}")

print("\n按能力类别拆（只取自建真实题，每类 20 题）：")
print(f"{'模型':<7}" + ''.join(f'{c:>10}' for c in CATS))
for name in models:
    row = [acc(batches[name], lambda c, k=k: c['cat'] == k and c['src'] == SRC[1]) for k in CATS]
    print(f"{name:<7}" + ''.join(f'{v*100:>9.0f}%' for v in row))

base = R['A 旗舰']
print("\n判定规则：真实准确率掉幅 ≤ 3 个点，且成本或延迟省 ≥ 2 倍，才值得把旗舰换下来。")
for name in ['B 均衡', 'C 轻量']:
    r = R[name]
    drop = (base['real'] - r['real']) * 100
    save, lsave = base['cost'] / r['cost'], base['lat'] / r['lat']
    ok = drop <= 3 and min(save, lsave) >= 2
    print(f"  {name}: 真实掉 {drop:+.1f} 个点｜成本省 {save:.1f} 倍｜延迟省 {lsave:.1f} 倍 → "
          f"{'换' if ok else '不换（掉点超阈值）'}")

print("\n同一条规则改用榜单同源分数来判断：")
for name in ['B 均衡', 'C 轻量']:
    r = R[name]
    dp = (base['pub'] - r['pub']) * 100
    dr = (base['real'] - r['real']) * 100
    print(f"  {name}: 榜单口径掉 {dp:+.1f} 个点，真实口径掉 {dr:+.1f} 个点 → "
          f"榜单把 {dr-dp:.1f} 个点的差距藏起来了")

print("\n最后一道约束是预算：月预算 5 万元，不同业务量下谁撑得住（括号内为该模型的自建真实准确率）")
print(f"{'月请求量':>12}" + ''.join(f'{n:>18}' for n in models))
for v in (2_000_000, 8_000_000, 30_000_000):
    cells = []
    for name in models:
        spend = v * R[name]['cost'] / 1000
        ok = spend <= 50000
        cells.append(f"{'√' if ok else '×'} {spend:,.0f}元({R[name]['real']*100:.0f}%)")
    print(f"{v:>12,}" + ''.join(f'{c:>18}' for c in cells))
