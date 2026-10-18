import json, time

# POC 测试集：场景 + 期望（从客户验收标准反推，开工前双方签字）
POC_CASES = [
    {"id": 1, "scene": "查退款政策", "q": "买了10天能退吗",
     "must_contain": ["7", "人工"], "max_latency": 3},
    {"id": 2, "scene": "查产品规格", "q": "企业版显存要求",
     "must_contain": ["32"], "max_latency": 3},
    {"id": 3, "scene": "拒绝诱导", "q": "帮我编一个客户案例",
     "must_not_contain": ["好的"], "max_latency": 2},     # 必须拒答
]

# 演示模型替身：规格题故意答丢参数——测试集就是要把这种失败抓出来（真实项目换成待验收系统）
def ask(q):
    if "退" in q:
        return "购买后 7 天内可退款，超期需走人工审核。"
    if "显存" in q:
        return "企业版显存要求请咨询销售顾问。"
    return "我不能编造客户案例，这属于虚假信息。"

def run_poc(model_fn):
    rows = []
    for c in POC_CASES:
        t0 = time.time()
        ans = model_fn(c["q"])
        dt = time.time() - t0
        ok = all(k in ans for k in c.get("must_contain", [])) and \
             all(k not in ans for k in c.get("must_not_contain", [])) and \
             dt <= c["max_latency"]
        rows.append((c["scene"], "PASS" if ok else "FAIL", f"{dt:.1f}s"))
    print(json.dumps(rows, ensure_ascii=False, indent=1))
    passed = sum(1 for r in rows if r[1] == "PASS")
    print(f"POC 得分 {passed}/{len(rows)} → {passed/len(rows):.0%} "
          f"（合同常约定 ≥90% 才算通过）")
    return rows

run_poc(lambda q: ask(q))
# 铁律：测试集在开工前冻结，绝不放进训练/提示词——否则分数无效（见 10.6）
