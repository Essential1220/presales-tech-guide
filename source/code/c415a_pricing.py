# 4.15 API 侧成本账：多轮重复计费、输出更贵、缓存与路由能省多少
p_in, p_out = 2.0 / 1e6, 8.0 / 1e6       # 教学价格，元 / token，不代表现价
SYS = 900                                 # 系统提示词 + 工具说明，固定不变
TURN_IN, TURN_OUT = 500, 200              # 每轮：用户新输入、模型输出


def cost_multiturn(turns, strategy, cache_hit=0.0):
    """按不同历史管理策略，算 n 轮对话的总成本（元）"""
    total_in = 0
    total_out = 0
    for t in range(1, turns + 1):
        if strategy == '全量重发':
            hist = (TURN_IN + TURN_OUT) * (t - 1)
        elif strategy == '只留最近 4 轮':
            keep = min(t - 1, 4)
            hist = (TURN_IN + TURN_OUT) * keep
        elif strategy == '旧轮摘要压缩':
            old = max(0, t - 1 - 2)                       # 最近 2 轮原文；更早历史按压缩率估算
            hist = (TURN_IN + TURN_OUT) * min(t - 1, 2) + 0.15 * (TURN_IN + TURN_OUT) * old
        sent_in = SYS + hist + TURN_IN
        # 固定前缀（系统提示）可命中缓存，命中部分按 2 折计
        cacheable = min(SYS, sent_in) * cache_hit
        total_in += sent_in - cacheable * 0.8
        total_out += TURN_OUT
    return total_in * p_in + total_out * p_out


print('教学价格/折扣假设：输入 2、输出 8 元/百万 token；缓存命中输入按原价 20% 计。')
print('仅本地算术估算，不调用服务；固定前缀命中量是假设，不是实际缓存命中服务。')
print('① 多轮对话：假设每轮携带所选历史，并按输入计费；不代表所有 API 都无状态。')
print('摘要仅按旧历史压缩至 15% 估算，不含摘要生成费；保留最近 2 轮原文。')
print(f"{'策略':<16}{'20 轮成本':>11}{'40 轮成本':>11}{'相对全量(40 轮)':>18}")
base40 = cost_multiturn(40, '全量重发')
for st in ('全量重发', '只留最近 4 轮', '旧轮摘要压缩'):
    c20, c40 = cost_multiturn(20, st), cost_multiturn(40, st)
    print(f"{st:<16}{c20:>10.5f}元{c40:>10.5f}元{c40 / base40:>17.2f}x")
print(f"  → 40 轮全量 {base40:.5f} 元；最近 4 轮 "
      f"{cost_multiturn(40, '只留最近 4 轮'):.5f} 元，省 {(1 - cost_multiturn(40, '只留最近 4 轮') / base40) * 100:.1f}%。")
print('    裁剪、摘要会丢信息；需评测质量，不能据此删除原始会话或合规记录。')

print('\n② 缓存假设：仅固定的 900 token 前缀每轮全命中，命中部分按 2 折计。')
for turns in (5, 20, 40):
    nocc = cost_multiturn(turns, '全量重发', 0.0)
    yes = cost_multiturn(turns, '全量重发', 1.0)
    print(f"  {turns:>3} 轮：不命中 {nocc:.5f} 元 → 命中 {yes:.5f} 元，省 {(1 - yes / nocc) * 100:.1f}%")
print('  → 本玩具中固定前缀被增长历史稀释；真实服务也可能复用追加历史的匹配前缀。')
print('    匹配看 token 前缀及模型等配置，不是语义相同即可；实际规则与命中量须查服务用量。')

print('\n③ 教学输出单价是输入的 4 倍：固定输入，只改变输出长度')
for name, ti, to in (('啰嗦回答（带解释）', 1800, 900),
                     ('精简回答（直接结论）', 1800, 250),
                     ('结构化输出（JSON）', 1800, 120)):
    print(f"  {name:<20}输入 {ti:>5,} + 输出 {to:>4,} = {ti * p_in + to * p_out:>7.5f} 元"
          f"（输出占成本 {(to * p_out) / (ti * p_in + to * p_out) * 100:>5.1f}%）")
rich = 1800 * p_in + 900 * p_out
lean = 1800 * p_in + 250 * p_out
print(f'  → 输出从 900 压到 250 token，成本降 {(1 - lean / rich) * 100:.1f}%。')
print('    限长或结构化都可能损失解释、字段和任务质量；JSON 不保证更短。')

print('\n④ 教学路由价格：旗舰输入 2、输出 8；轻量输入 0.5、输出 2 元/百万 token。')
print('按请求分流，每个请求只计一个模型分支；不是轻量失败再升级。')
p_f = (2.0 / 1e6, 8.0 / 1e6)               # 旗舰：输入 2 元/输出 8 元 每百万
p_l = (0.5 / 1e6, 2.0 / 1e6)               # 轻量：输入 0.5 元/输出 2 元 每百万
N, easy_share = 1_000_000, 0.8
per_f = (1500 * p_f[0] + 350 * p_f[1])
per_l = (1500 * p_l[0] + 350 * p_l[1])
all_flag = N * per_f
routed = N * easy_share * per_l + N * (1 - easy_share) * per_f
print(f"  全部走旗舰：{all_flag:,.0f} 元（单请求 {per_f * 1000:.2f} 厘）")
print(f"  80% 走轻量 + 20% 直接走旗舰：{routed:,.0f} 元，省 {(1 - routed / all_flag) * 100:.0f}%")
print('  可路由比例敏感度（假设两分支输入/输出长度一致）：')
for share in (0.5, 0.65, 0.8, 0.9):
    r = N * share * per_l + N * (1 - share) * per_f
    print(f"    可路由占 {share:>4.0%}：{r:,.0f} 元（省 {(1 - r / all_flag) * 100:>4.1f}%）")
print('  → 先评测轻量模型质量、可路由比例与误判；还受模型单价、实际长度影响。')
print('    上述费用未计路由器、验证器、失败升级、重试及质量损失的开销。')

print('\n⑤ Batch：仅假设适用请求的 token 费打 5 折，不代表现价或完成时限。')
print(f"  同步调用 100 万请求：{all_flag:,.0f} 元")
print(f"  教学假设下异步批量：{all_flag * 0.5:,.0f} 元，省 50%（未计其他费用）")
print('  → 折扣、队列、可用模型、配额和完成期限依服务；不是所有异步任务都应使用 Batch。')
