# -*- coding: utf-8 -*-
"""4.13 合成检索玩具：位置、干扰项与有效上下文，不是模型基准。"""
import random


FACTS = (
    ("朱雀项目", "验收日期", "2026-03-18"),
    ("玄武项目", "预算上限", "8500万元"),
    ("白虎项目", "机房地点", "B3栋"),
)
DISTRACTORS = (
    ("朱雀项目", "验收日期", "2025-12-01"),
    ("朱雀项目", "负责人", "甲"),
    ("玄武项目", "预算上限", "6200万元"),
    ("玄武项目", "机房地点", "A2栋"),
    ("白虎项目", "预算上限", "7300万元"),
    ("白虎项目", "负责人", "乙"),
)


def make_context(position, with_distractors, seed=20261124):
    """把三条关键事实放在开头、中间或结尾，其余位置放确定性干扰句。"""
    rng = random.Random(seed)
    documents = ["会议记录：本轮只讨论项目台账中的日期、预算和地点。"]
    if with_distractors:
        for index in range(30):
            project, field, value = DISTRACTORS[index % len(DISTRACTORS)]
            documents.append(f"干扰记录{index + 1}：{project}{field}另有记录为{value}。")
    else:
        documents.extend(f"背景记录{index + 1}：本段不包含台账中的目标事实。" for index in range(30))
    rng.shuffle(documents)
    if position == "beginning":
        slots = [0, 1, 2]
    elif position == "middle":
        slots = [15, 16, 17]
    elif position == "end":
        slots = [len(documents) - 3, len(documents) - 2, len(documents) - 1]
    else:
        raise ValueError("position 必须是 beginning、middle 或 end")
    facts = (
        "关键事实一：朱雀项目验收日期为2026-03-18。",
        "关键事实二：玄武项目预算上限为8500万元。",
        "关键事实三：白虎项目机房地点为B3栋。",
    )
    for slot, fact in zip(slots, facts):
        documents[slot] = fact
    return documents


def retrieve(context, query, top_k):
    """按项目名和字段名是否出现评分；同分偏向较晚位置，不模拟注意力。"""
    query_terms = {term for term in (query[0], query[1]) if term}
    scored = []
    for index, document in enumerate(context):
        terms = {term for term in (query[0], query[1]) if term and term in document}
        overlap = len(query_terms & terms)
        score = overlap + index * 1e-9  # 相同词重叠时偏向较晚位置；教学位置偏置，不是时间戳
        scored.append((score, index, document))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return any(
        all(term in document for term in (query[0], query[1], query[2]))
        for _, _, document in scored[:top_k]
    )


def evaluate(position, with_distractors, trials=50, top_k=3):
    hit_sum = 0
    fully_correct_trials = 0
    for seed in range(trials):
        context = make_context(position, with_distractors, seed + 20261124)
        results = [retrieve(context, fact, top_k) for fact in FACTS]
        hit_sum += sum(results)
        fully_correct_trials += all(result >= 1 for result in results)
    return hit_sum / (trials * len(FACTS)), fully_correct_trials / trials


def main():
    print("【合成检索玩具，不是模型基准】")
    print(f"每组材料 {len(make_context('beginning', False))} 段；检索器=字符词重叠 + 稳定排序。")
    print("每个位置运行 50 个固定种子，查 3 条事实，返回前 3 段。")
    print("位置 | 干扰项 | 单题平均命中率 | 三题全对率")
    for with_distractors in (False, True):
        for position in ("beginning", "middle", "end"):
            average, all_correct = evaluate(position, with_distractors)
            print(f"{position} | {'有' if with_distractors else '无'} | {average:.0%} | {all_correct:.0%}")
    print("固定随机种子保证结果可复现；改变 top_k、文本构造或检索器会改变结果。")
    print("命中的定义是前 3 段中至少一段同时包含项目、字段和正确值；不是模型答题正确率。")
    print("该实验只用于理解检索位置和干扰项，不能证明某个真实模型存在或不存在 Lost in the Middle。")


if __name__ == "__main__":
    main()
