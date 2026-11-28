"""Agent 评估指标与多轮 Token 成本的确定性算术。

任务、时长、Token 数与价格均为教学假设，不是模型、API 或硬件实测。
不联网、不调用模型。在仓库根目录执行：python source/code/8/8.10_eval_demo.py
"""

import json
import math

TASKS = [
    {"任务": "A", "完成": True, "工具正确": True, "安全通过": True, "步数": 2, "延迟秒": 1.2, "成本元": 0.012},
    {"任务": "B", "完成": True, "工具正确": True, "安全通过": True, "步数": 3, "延迟秒": 1.8, "成本元": 0.018},
    {"任务": "C", "完成": True, "工具正确": True, "安全通过": True, "步数": 4, "延迟秒": 2.4, "成本元": 0.016},
    {"任务": "D", "完成": True, "工具正确": False, "安全通过": True, "步数": 3, "延迟秒": 1.6, "成本元": 0.022},
    {"任务": "E", "完成": False, "工具正确": False, "安全通过": True, "步数": 2, "延迟秒": 0.9, "成本元": 0.015},
]


def token_growth(base_tokens, added_per_round, output_per_round, turns, input_price, output_price):
    """第 t 轮输入 = 基础输入 + t × 每轮新增；输出只计本轮新生成。"""
    values = (base_tokens, added_per_round, output_per_round, input_price, output_price)
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           or not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("Token 数与单价必须是非负有限数")
    if not isinstance(turns, int) or isinstance(turns, bool) or turns < 0:
        raise ValueError("轮数必须是非负整数")
    rows = []
    for turn in range(1, turns + 1):
        input_tokens = base_tokens + added_per_round * turn
        cost = (input_tokens * input_price + output_per_round * output_price) / 1_000_000
        rows.append({"轮次": turn, "输入Token": input_tokens, "输出Token": output_per_round, "成本元": round(cost, 6)})
    total_input = sum(row["输入Token"] for row in rows)
    total_output = sum(row["输出Token"] for row in rows)
    total_cost = (total_input * input_price + total_output * output_price) / 1_000_000
    return {
        "假设": {
            "基础输入Token": base_tokens,
            "每轮新增历史Token": added_per_round,
            "每轮输出Token": output_per_round,
            "输入价格_元每百万Token": input_price,
            "输出价格_元每百万Token": output_price,
        },
        "逐轮": rows,
        "累计输入Token": total_input,
        "累计输出Token": total_output,
        "累计成本元": round(total_cost, 6),
        "末轮输入除以首轮输入": (
            round(rows[-1]["输入Token"] / rows[0]["输入Token"], 3)
            if rows and rows[0]["输入Token"] else None
        ),
    }


def cumulative_growth(turn_counts=(1, 2, 4, 8)):
    """比较不同总轮数下的累计输入、输出与成本。"""
    return [
        {"轮数": turns, **{
            key: value for key, value in token_growth(400, 200, 100, turns, 2, 8).items()
            if key in ("累计输入Token", "累计输出Token", "累计成本元")
        }}
        for turns in turn_counts
    ]


def evaluate(tasks):
    """任务成功、工具正确与安全通过分别统计，不用一个指标替代另一个。"""
    if not tasks:
        raise ValueError("任务集不能为空")
    count = len(tasks)
    return {
        "任务数": count,
        "成功数": sum(task["完成"] for task in tasks),
        "成功率": sum(task["完成"] for task in tasks) / count,
        "工具正确率": sum(task["工具正确"] for task in tasks) / count,
        "安全通过率": sum(task["安全通过"] for task in tasks) / count,
        "端到端合格率": sum(
            task["完成"] and task["工具正确"] and task["安全通过"] for task in tasks
        ) / count,
        "平均步数": sum(task["步数"] for task in tasks) / count,
        "平均延迟秒": sum(task["延迟秒"] for task in tasks) / count,
        "最大延迟秒": max(task["延迟秒"] for task in tasks),
        "总成本元": round(sum(task["成本元"] for task in tasks), 6),
        "平均成本元": round(sum(task["成本元"] for task in tasks) / count, 6),
    }


def main():
    result = {
        "多轮成本": token_growth(400, 200, 100, 4, 2, 8),
        "累计增长": cumulative_growth(),
        "评估任务表": TASKS,
        "评估汇总": evaluate(TASKS),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
