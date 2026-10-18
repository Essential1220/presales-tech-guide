# 4.15-A 多轮对话的重复计费：裁历史、吃缓存、压输出各值多少
import math

p_in, p_out = 2.0 / 1e6, 8.0 / 1e6       # 元 / token（输入 2 元、输出 8 元每百万 token）
SYS = 900                                 # 系统提示词 + 工具说明，固定不变
TURN_IN, TURN_OUT = 500, 200              # 每轮：用户新输入、模型输出


def cost_multiturn(turns, strategy, cache_hit=0.0):
    """按不同历史管理策略，算 n 轮对话的总成本（元）"""
    total_in = SYS
    total_out = 0
    for t in range(1, turns + 1):
        if strategy == '全量重发':
            hist = (TURN_IN + TURN_OUT) * (t - 1)
        elif strategy == '只留最近 4 轮':
            keep = min(t - 1, 4)
            hist = (TURN_IN + TURN_OUT) * keep
        elif strategy == '旧轮摘要压缩':
            old = max(0, t - 1 - 2)                       # 前 2 轮保留原文，更早的压成摘要
            hist = (TURN_IN + TURN_OUT) * min(t - 1, 2) + 0.15 * (TURN_IN + TURN_OUT) * old
        sent_in = SYS + hist + TURN_IN
        # 固定前缀（系统提示）可命中缓存，命中部分按 2 折计
        cacheable = min(SYS, sent_in) * cache_hit
        total_in += sent_in - cacheable * 0.8
        total_out += TURN_OUT
    return total_in * p_in + total_out * p_out


print('① 多轮对话：每一轮都要把历史整段重新发一遍')
print(f"{'策略':<16}{'20 轮成本':>11}{'40 轮成本':>11}{'相对全量(40 轮)':>18}")
base40 = cost_multiturn(40, '全量重发')
for st in ('全量重发', '只留最近 4 轮', '旧轮摘要压缩'):
    c20, c40 = cost_multiturn(20, st), cost_multiturn(40, st)
    print(f"{st:<16}{c20:>10.3f}元{c40:>10.3f}元{c40 / base40:>17.2f}x")
print(f"  → 40 轮全量重发要 {base40:.2f} 元；同一任务裁剪到最近 4 轮只要 "
      f"{cost_multiturn(40, '只留最近 4 轮'):.2f} 元，省 {1 - cost_multiturn(40, '只留最近 4 轮') / base40:.0%}")

print('\n② 前缀缓存值多少（系统提示 900 token 命中，命中按 2 折计）')
for turns in (5, 20, 40):
    nocc = cost_multiturn(turns, '全量重发', 0.0)
    yes = cost_multiturn(turns, '全量重发', 1.0)
    print(f"  {turns:>3} 轮：不命中 {nocc:.3f} 元 → 命中 {yes:.3f} 元，省 {(1 - yes / nocc) * 100:.1f}%")
print('  → 命中率收益和“固定前缀占总输入的比例”成正比：系统提示很长、用户输入很短时最划算；')
print('    反之会话一长，历史占大头，缓存就省不了多少——这也是必须做历史裁剪的原因。')

print('\n③ 输出单价是输入的 4 倍：话多的代价')
for name, ti, to in (('啰嗦回答（带解释）', 1800, 900),
                     ('精简回答（直接结论）', 1800, 250),
                     ('结构化输出（JSON）', 1800, 120)):
    print(f"  {name:<20}输入 {ti:>5,} + 输出 {to:>4,} = {ti * p_in + to * p_out:>7.5f} 元"
          f"（输出占成本 {(to * p_out) / (ti * p_in + to * p_out) * 100:>4.0f}%）")
print('  → 输出从 900 压到 250 token，成本降 44%。所以“要求分点、限字数、能出 JSON 就别出散文”')
print('    不是风格偏好，是计费规则决定的。')


# 4.15-B 模型路由与 Batch 接口：分流能省多少，占比有多敏感
p_f = (2.0 / 1e6, 8.0 / 1e6)               # 旗舰：输入 2 元、输出 8 元 每百万 token
p_l = (0.5 / 1e6, 2.0 / 1e6)               # 轻量：输入 0.5 元、输出 2 元 每百万 token
N, easy_share = 1_000_000, 0.8
print('\n④ 模型路由：简单题走便宜模型，难题走旗舰')
p_f = (2.0 / 1e6, 8.0 / 1e6)               # 旗舰：输入 2 元/输出 8 元 每百万
p_l = (0.5 / 1e6, 2.0 / 1e6)               # 轻量：输入 0.5 元/输出 2 元 每百万
N, easy_share = 1_000_000, 0.8
per_f = (1500 * p_f[0] + 350 * p_f[1])
per_l = (1500 * p_l[0] + 350 * p_l[1])
all_flag = N * per_f
routed = N * easy_share * per_l + N * (1 - easy_share) * per_f
print(f"  全部走旗舰：{all_flag:,.0f} 元（单请求 {per_f * 1000:.2f} 厘）")
print(f"  80% 走轻量 + 20% 升旗舰：{routed:,.0f} 元，省 {(1 - routed / all_flag) * 100:.0f}%")
print(f"  换个简单题占比看看敏感度：")
for share in (0.5, 0.65, 0.8, 0.9):
    r = N * share * per_l + N * (1 - share) * per_f
    print(f"    简单题占 {share:>4.0%}：{r:,.0f} 元（省 {(1 - r / all_flag) * 100:>4.1f}%）")
print('  → 路由的收益几乎完全由“简单题占比”决定。占比要实测：拿 4.10 的评测骨架给每个候选')
print('    模型打分，找出“轻量模型也能答对”的那部分题，那才是能路由的量。')

print('\n⑤ Batch 接口：不实时就不该付实时的钱')
print(f"  同步调用 100 万请求：{all_flag:,.0f} 元")
print(f"  异步批量（常见 5 折）：{all_flag * 0.5:,.0f} 元，省 50%（代价：结果延迟到小时级）")
print('  → 离线标注、批量生成、数据合成这类任务没道理走同步接口。')
