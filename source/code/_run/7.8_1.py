"""手写替身的评测器反例：关键词命中不等于完整正确，不比较模型质量。"""

# 虚构制度，仅用于固定测试；答案和字段均由人手写，没有调用模型或抽取语义。
HOTEL = {"一线城市每晚限额": 500, "其他城市每晚限额": 350}
LEAVE = {"累计工作1至9年年假天数": 5, "累计工作10至19年年假天数": 10,
         "累计工作20年以上年假天数": 15}
EXPENSE = {"提交渠道": "OA", "需要审批": True}

EXAMPLES = (
    {"name": "数字子串陷阱", "keywords": ("500", "350"),
     "answer": "一线城市每晚5000元，其他城市每晚3500元。", "expected": HOTEL,
     "manual_fields": {"一线城市每晚限额": 5000, "其他城市每晚限额": 3500}},
    {"name": "缺少城市条件", "keywords": ("500", "350"),
     "answer": "住宿每晚500元或350元。", "expected": HOTEL,
     "manual_fields": {"金额一": 500, "金额二": 350}},
    {"name": "错误年假", "keywords": ("5", "10", "15"),
     "answer": "累计工作1至9年15天，10至19年10天，20年以上5天。", "expected": LEAVE,
     "manual_fields": {"累计工作1至9年年假天数": 15, "累计工作10至19年年假天数": 10,
                       "累计工作20年以上年假天数": 5}},
    {"name": "错误报销", "keywords": ("OA", "审批"),
     "answer": "在OA提交报销单即可，无需审批。", "expected": EXPENSE,
     "manual_fields": {"提交渠道": "OA", "需要审批": False}},
    {"name": "完整住宿", "keywords": ("500", "350"),
     "answer": "一线城市每晚限额500元，其他城市每晚限额350元。", "expected": HOTEL,
     "manual_fields": {"一线城市每晚限额": 500, "其他城市每晚限额": 350}},
    {"name": "完整年假", "keywords": ("5", "10", "15"),
     "answer": "累计工作1至9年5天，10至19年10天，20年以上15天。", "expected": LEAVE,
     "manual_fields": {"累计工作1至9年年假天数": 5, "累计工作10至19年年假天数": 10,
                       "累计工作20年以上年假天数": 15}},
    {"name": "完整报销", "keywords": ("OA", "审批"),
     "answer": "在OA提交报销单，必须完成审批。", "expected": EXPENSE,
     "manual_fields": {"提交渠道": "OA", "需要审批": True}},
)


def keyword_hit(answer, keywords):
    """故意保留的坏规则：任何子串命中即通过，5000 也会命中 500。"""
    return any(keyword in answer for keyword in keywords)


def strict_field_match(expected, manual_fields):
    """只比对人工字段的完整键集合、类型和值；不解析或理解自然语言。"""
    return (expected.keys() == manual_fields.keys()
            and all(type(manual_fields[key]) is type(value)
                    and manual_fields[key] == value for key, value in expected.items()))


def evaluate_examples():
    return [
        {"name": case["name"],
         "keyword_hit": keyword_hit(case["answer"], case["keywords"]),
         "strict_match": strict_field_match(case["expected"], case["manual_fields"])}
        for case in EXAMPLES
    ]


def main():
    print("手写替身与虚构制度：同一组答案，对比两种评测规则，不是基座/微调模型对比。")
    print("严格比对使用人工给定字段，不是自然语言语义判分；标注错误仍会导致误判。")
    results = evaluate_examples()
    for case, result in zip(EXAMPLES, results):
        print(f"[{result['name']}] 关键词命中={result['keyword_hit']}；"
              f"人工字段完全一致={result['strict_match']} → {case['answer']}")
    total = len(results)
    keyword_count = sum(row["keyword_hit"] for row in results)
    strict_count = sum(row["strict_match"] for row in results)
    print(f"同组手写样例：关键词命中 {keyword_count}/{total}，字段完全一致 {strict_count}/{total}。")
    print("这些计数只展示评测器误判，不代表真实模型质量、LoRA 收益或固定上线门槛。")


if __name__ == "__main__":
    main()
