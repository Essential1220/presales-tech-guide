def monthly_llm_cost(
    daily_requests,           # 每天请求数
    avg_input_tokens=800,     # 平均输入（提示词+资料）
    avg_output_tokens=300,    # 平均输出
    price_in=2.5, price_out=10,   # 美元 / 百万 Token（输入/输出常分开计价）
):
    in_tok = daily_requests * 30 * avg_input_tokens
    out_tok = daily_requests * 30 * avg_output_tokens
    cost = in_tok / 1e6 * price_in + out_tok / 1e6 * price_out
    return cost, in_tok + out_tok

scenarios = [
    ("客服机器人", 5000, 1200, 400),
    ("内部知识库问答", 800, 3000, 500),     # RAG：输入长（塞资料），输出短
    ("营销文案生成", 500, 300, 2000),       # 输出长
]
for name, q, ti, to in scenarios:
    cost, tok = monthly_llm_cost(q, ti, to)
    print(f"{name}: 日均 {q} 次 → 月 {tok/1e6:.1f}M Token → 约 ${cost:.0f}/月")
# 三条降本杠杆（对应 13.27）：
# ① 便宜模型跑简单请求（路由分流） ② 压输入（RAG 检索少而精） ③ 缓存命中（相同问题不重算）
