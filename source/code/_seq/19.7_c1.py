import json, statistics, datetime

def daily_report(logs):
    """logs: [{ts, latency, tokens, feedback_score, refused}]"""
    lat = [l["latency"] for l in logs]
    cost = sum(l["tokens"] for l in logs) / 1e6 * 2.5        # 按单价折算
    score = statistics.mean([l["feedback_score"] for l in logs])
    refused = sum(1 for l in logs if l["refused"]) / len(logs)
    return {
        "date": datetime.date.today().isoformat(),
        "calls": len(logs),
        "p95_latency": round(sorted(lat)[int(len(lat) * 0.95)], 2),
        "cost_usd": round(cost, 2),
        "avg_score": round(score, 3),        # 点踩/点赞均分，质量代理指标
        "refuse_rate": round(refused, 3),    # 拒答率突然升高 = 检索/提示词出了问题
    }

def alert(today, yesterday):
    if today["p95_latency"] > yesterday["p95_latency"] * 1.5:
        print("告警：延迟劣化 50%+，查模型服务和依赖")
    if today["avg_score"] < 0.6:
        print("告警：满意率跌破 60%，拉 badcase 人工复盘")
    if today["cost_usd"] > 200:
        print("告警：单日成本超预算，查是否有异常调用/死循环 Agent")
# 三个运营节奏：日巡检（自动化）、周复盘（人工看 badcase）、月汇报（给客户的 SLA 报告）
# 漂移监控：输入话题分布变化 → 检索命中率下降 → 效果滑坡，链条每一环都要埋点
