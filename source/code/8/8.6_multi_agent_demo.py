"""多 Agent 的并行收益算术。

durations 是假设计算，不是硬件或模型性能实测；不调用网络或模型。
在仓库根目录执行：python source/code/8/8.6_multi_agent_demo.py
"""

import json
import math


def parallel_arithmetic(durations, coordination_seconds):
    """串行耗时为总和；理想并行耗时为最慢子任务加固定协调时间。"""
    durations = list(durations)
    values = durations + [coordination_seconds]
    if not durations or any(isinstance(value, bool) or not isinstance(value, (int, float))
                            or not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("子任务列表不能为空；耗时与协调时间必须是非负有限数")
    serial = sum(durations)
    parallel = max(durations) + coordination_seconds
    return {
        "子任务数": len(durations),
        "各子任务假定时长_秒": durations,
        "串行_秒": serial,
        "理想并行_秒": parallel,
        "协调固定开销_秒": coordination_seconds,
        "加速倍数": round(serial / parallel, 3) if parallel else None,
        "缩短_秒": serial - parallel,
        "并行不再节省时间的协调上限_秒": serial - max(durations),
    }


def main():
    result = parallel_arithmetic([6, 6, 6, 6], 2)
    result["公开案例倍数_仅复算"] = {
        "来源": "https://www.anthropic.com/engineering/built-multi-agent-research-system",
        "聊天为1倍": 1,
        "单Agent为4倍": 4,
        "多Agent为15倍": 15,
        "多Agent除以单Agent": 15 / 4,
        "内部研究评测相对提升_百分比": 90.2,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
