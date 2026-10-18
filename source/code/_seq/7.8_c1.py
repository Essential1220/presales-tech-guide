eval_set = [
    {"q": "出差住宿标准", "keywords": ["500", "350"]},     # 命中关键词即得分
    {"q": "年假有几天", "keywords": ["5", "10", "15"]},
    {"q": "报销流程", "keywords": ["OA", "审批"]},
]

# 演示模型替身：基座答不准、微调版答到点上（真实项目换成两次真实模型调用）
def ask_base(q):
    return {"出差住宿标准": "出差可以住酒店，标准请咨询财务。",
            "年假有几天": "年假天数与工龄有关，请查看员工手册。",
            "报销流程": "请填写报销单后提交。"}[q]

def ask_tuned(q):
    return {"出差住宿标准": "一线城市每晚 500 元，其他城市 350 元。",
            "年假有几天": "满 1 年 5 天，满 10 年 10 天，满 20 年 15 天。",
            "报销流程": "在 OA 提交报销单，走审批流程。"}[q]

def score(model_fn, name):
    hit, total = 0, 0
    detail = []
    for case in eval_set:
        ans = model_fn(case["q"])                       # 调用模型回答
        ok = any(k in ans for k in case["keywords"])    # 关键词命中判定
        hit += ok
        total += 1
        detail.append((case["q"], ok, ans[:30]))
    print(f"[{name}] 命中率 {hit}/{total} = {hit/total:.0%}")
    for q, ok, ans in detail:
        print(f"  {'√' if ok else '×'} {q} → {ans}")
    return hit / total

base  = score(lambda q: ask_base(q),  "基座模型")
tuned = score(lambda q: ask_tuned(q), "LoRA微调版")
print(f"提升 {tuned - base:+.0%} → 超过 15 个百分点才值得上线，否则继续调数据")
# 上线前再加一轮"坏问题"测试：闲聊、越界、套话——防退化和防幻觉同样重要
