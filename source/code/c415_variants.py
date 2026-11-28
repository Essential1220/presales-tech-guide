# -*- coding: utf-8 -*-
"""c415_variants.py —— 4.15 的「换个数自己走一遍」与「改哪会坏」实测脚本。

口径与 4.15-A 一致：系统提示 900 token，每轮输入 500 / 输出 200，
教学输入价 2 元每百万 token、输出价 8 元每百万 token；缓存命中输入按 2 折计。
仅本地算术估算，不接入缓存服务；摘要仅按压缩率估算，不含摘要生成费。
"""
p_in, p_out = 2.0 / 1e6, 8.0 / 1e6
SYS = 900
TURN_IN, TURN_OUT = 500, 200


def cost_multiturn(turns, strategy='全量重发', cache_hit=0.0, sys_=None,
                   p_in_=None, p_out_=None, keep=4, shrink=0.15):
    sys_ = SYS if sys_ is None else sys_
    p_in_ = p_in if p_in_ is None else p_in_
    p_out_ = p_out if p_out_ is None else p_out_
    total_in = 0
    total_out = 0
    for t in range(1, turns + 1):
        if strategy == '全量重发':
            hist = (TURN_IN + TURN_OUT) * (t - 1)
        elif strategy == '只留最近':
            hist = (TURN_IN + TURN_OUT) * min(t - 1, keep)
        elif strategy == '旧轮摘要压缩':
            old = max(0, t - 1 - 2)
            hist = (TURN_IN + TURN_OUT) * min(t - 1, 2) + shrink * (TURN_IN + TURN_OUT) * old
        sent_in = sys_ + hist + TURN_IN
        cacheable = min(sys_, sent_in) * cache_hit
        total_in += sent_in - cacheable * 0.8
        total_out += TURN_OUT
    return total_in * p_in_ + total_out * p_out_


print('教学价格/折扣假设：输入 2、输出 8 元/百万 token；仅 900 token 固定前缀可命中，按 2 折计。')
print('缓存为假设命中量，不是实际命中服务；摘要按压缩率估算，不含摘要生成费和质量损失。')
print('【对账】正文①②③ 的数字先复现一遍')
base40 = cost_multiturn(40, '全量重发')
for st in ('全量重发', '只留最近', '旧轮摘要压缩'):
    kw = {'keep': 4, 'shrink': 0.15}
    c20, c40 = cost_multiturn(20, st, **kw), cost_multiturn(40, st, **kw)
    print(f'  {st:<8} 20 轮 {c20:7.3f} 元｜40 轮 {c40:7.3f} 元｜相对全量(40轮) {c40 / base40:.2f}x')
print(f'  ② 缓存：', '｜'.join(
    f'{t}轮 {cost_multiturn(t, "全量重发", 0.0):.5f}→{cost_multiturn(t, "全量重发", 1.0):.5f} 元'
    f' 省{(1 - cost_multiturn(t, "全量重发", 1.0) / cost_multiturn(t, "全量重发", 0.0)) * 100:.1f}%'
    for t in (5, 20, 40)))
for name, ti, to in (('啰嗦', 1800, 900), ('精简', 1800, 250), ('JSON', 1800, 120)):
    print(f'  ③ {name}：{ti * p_in + to * p_out:.5f} 元｜输出占 {(to * p_out) / (ti * p_in + to * p_out) * 100:.0f}%')

# ────────────────────────── ② 换个数 ──────────────────────────
print('\n【换个数 1】输出/输入价比从 4 倍改成 1 倍 / 10 倍，"压输出"还值多少')
for ratio in (1.0, 4.0, 10.0):
    pi = 2.0 / 1e6
    po = pi * ratio
    rich = 1800 * pi + 900 * po
    lean = 1800 * pi + 250 * po
    print(f'  价比 {ratio:>4.0f}x：啰嗦 {rich:.5f} 元｜精简 {lean:.5f} 元｜省 {(1 - lean / rich) * 100:5.1f}%')

print('\n【换个数 2】轮数 5 / 20 / 40 / 100，三种策略的相对成本')
print(f"  {'轮数':>5}{'全量重发':>11}{'只留最近4':>11}{'摘要压缩':>11}{'只留/全量':>11}{'摘要/全量':>11}")
for turns in (5, 20, 40, 100):
    a = cost_multiturn(turns, '全量重发')
    b = cost_multiturn(turns, '只留最近')
    c = cost_multiturn(turns, '旧轮摘要压缩')
    print(f'  {turns:>5}{a:>10.3f}元{b:>10.3f}元{c:>10.3f}元{b / a:>10.2f}x{c / a:>10.2f}x')

print('\n【换个数 3】系统提示 200 / 900 / 5000 token，缓存的收益跟着怎么变')
for s in (200, 900, 5000):
    for turns in (20, 40):
        nocc = cost_multiturn(turns, '全量重发', 0.0, sys_=s)
        yes = cost_multiturn(turns, '全量重发', 1.0, sys_=s)
        print(f'  SYS={s:>5} {turns:>3} 轮：不命中 {nocc:.5f} → 命中 {yes:.5f} 元，省 {(1 - yes / nocc) * 100:5.1f}%')

print('\n【换个数 4】摘要压缩率 0.05 / 0.15 / 0.40，摘要策略什么时候赢过"只留最近 4 轮"')
print(f"  {'压缩率':>7}" + ''.join(f'{t:>12}轮' for t in (20, 40, 100)))
for shrink in (0.05, 0.15, 0.40, 0.70):
    row = []
    for t in (20, 40, 100):
        c = cost_multiturn(t, '旧轮摘要压缩', shrink=shrink)
        b = cost_multiturn(t, '只留最近')
        row.append(f'{c / b:>8.2f}x')
    print(f'  {shrink:>7.2f}' + ''.join(f'{x:>12}' for x in row) + '   (与只留最近 4 轮之比，<1 表示摘要更省)')

# ────────────────────────── ③ 改哪会坏 ──────────────────────────
print('\n【改哪会坏 1】错误：从全量输入费用中只减命中部分的 20%，而不是减 80%。')
print('  正确等价式：(总量 - 命中量) + 命中量 * 0.2 = 总量 - 命中量 * 0.8。')
print('  命中部分单独乘 0.2 是正确计价，错误的是从总量仅减去命中量 * 0.2。')


def cost_cache_bug(turns, cache_hit=1.0, mode='right'):
    total_in, total_out = 0, 0
    for t in range(1, turns + 1):
        hist = (TURN_IN + TURN_OUT) * (t - 1)
        sent_in = SYS + hist + TURN_IN
        cacheable = min(SYS, sent_in) * cache_hit
        total_in += sent_in if mode == 'none' else (
            sent_in - cacheable * 0.8 if mode == 'right' else sent_in - cacheable * 0.2)
        total_out += TURN_OUT
    return total_in * p_in + total_out * p_out


for turns in (5, 40):
    print(f'  {turns:>3} 轮：不缓存 {cost_cache_bug(turns, 1.0, "none"):.5f}｜'
          f'正确 {cost_cache_bug(turns, 1.0, "right"):.5f}｜'
          f'写反 {cost_cache_bug(turns, 1.0, "bug"):.5f} 元'
          f'｜少省 {(cost_cache_bug(turns, 1.0, "bug") - cost_cache_bug(turns, 1.0, "right")):.5f} 元')

print('\n【改哪会坏 2】历史长度漏掉模型输出那一半（只按用户输入算）')


def cost_hist_bug(turns, strategy='全量重发'):
    total_in, total_out = 0, 0
    for t in range(1, turns + 1):
        hist = TURN_IN * (t - 1)                                  # 漏了 TURN_OUT
        sent_in = SYS + hist + TURN_IN
        total_in += sent_in
        total_out += TURN_OUT
    return total_in * p_in + total_out * p_out


for turns in (20, 40):
    right = cost_multiturn(turns, '全量重发')
    bad = cost_hist_bug(turns)
    print(f'  {turns:>3} 轮：正确 {right:.5f} 元｜漏输出那一半 {bad:.5f} 元'
          f'｜低估 {(1 - bad / right) * 100:.1f}%')

print('\n【改哪会坏 3】违反本玩具“仅缓存 900 token 前缀”假设：整段输入都算命中。')
print('  不是说真实服务不能复用追加历史；实际命中量还受 token 前缀、配置与服务规则限制。')
for turns in (5, 40):
    total_in, total_out = 0, 0
    for t in range(1, turns + 1):
        hist = (TURN_IN + TURN_OUT) * (t - 1)
        sent_in = SYS + hist + TURN_IN
        total_in += sent_in - sent_in * 1.0 * 0.8                  # 把整段都当命中
        total_out += TURN_OUT
    bad = total_in * p_in + total_out * p_out
    right = cost_multiturn(turns, '全量重发', 1.0)
    print(f'  {turns:>3} 轮：正确 {right:.5f} 元｜整段都算命中 {bad:.5f} 元｜低估 {(1 - bad / right) * 100:.1f}%')

print('\n【改哪会坏 4】输出单价误用输入单价')
for name, ti, to in (('啰嗦', 1800, 900), ('精简', 1800, 250)):
    right = ti * p_in + to * p_out
    bad = (ti + to) * p_in
    print(f'  {name}：正确 {right:.5f} 元｜输出按输入价 {bad:.5f} 元｜低估 {(1 - bad / right) * 100:.1f}%')
rich = 1800 * p_in + 900 * p_out
lean = 1800 * p_in + 250 * p_out
bad_rich = (1800 + 900) * p_in
bad_lean = (1800 + 250) * p_in
print(f'  → 正确精简省 {(1 - lean / rich) * 100:.1f}%，误用单价后算成 {(1 - bad_lean / bad_rich) * 100:.1f}%。')
print('  优化次序不能仅看 token 量；要同时评测质量、长度、模型价格和工程开销。')
