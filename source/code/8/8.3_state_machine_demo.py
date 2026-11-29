"""有界单 Agent 状态机：检索制度、检查证据、完成或因上限停止。

不调用模型或网络。决策器按固定脚本行动，不证明真实模型会自主规划。
模型轮次费与工具费是教学假设，用于演示预算停止，不是 API 报价。
在仓库根目录执行：python source/code/8/8.3_state_machine_demo.py
"""

import json
import math

POLICY = {
    "住宿上限": 600,
    "发票要求": "需要合规发票",
    "报销期限": "出差结束后 30 天内",
}
REQUIRED_FACTS = tuple(POLICY)
MODEL_COST = 0.003
TOOL_COST = 0.001


def search_policy(query):
    """模拟只读检索工具；一次只返回查询真正命中的一条事实。"""
    for key, value in POLICY.items():
        if key in query:
            return {"ok": True, "fact": key, "value": value, "source": "内置差旅制度"}
    return {"ok": True, "fact": None, "value": None, "source": "内置差旅制度"}


class BoundedAgent:
    """max_rounds 限制决策轮次；每轮最多请求一个工具。"""

    def __init__(self, max_rounds=4, max_cost=0.015):
        if not isinstance(max_rounds, int) or isinstance(max_rounds, bool) or max_rounds < 1:
            raise ValueError("max_rounds 必须是至少为 1 的整数")
        if (isinstance(max_cost, bool) or not isinstance(max_cost, (int, float))
                or not math.isfinite(max_cost) or max_cost <= 0):
            raise ValueError("max_cost 必须是有限正数")
        self.max_rounds = max_rounds
        self.max_cost = max_cost

    def run(self):
        state = "检索"
        memory = {"facts": {}, "sources": {}}
        trace = []
        tool_calls = 0
        spent = 0.0
        answer = None
        status = "running"
        stop_reason = None

        queries = list(REQUIRED_FACTS)
        for round_number in range(1, self.max_rounds + 1):
            estimated = MODEL_COST + (TOOL_COST if state == "检索" else 0.0)
            if round(spent + estimated, 12) > round(self.max_cost, 12):
                status = "budget_exhausted"
                stop_reason = "estimated_round_cost_exceeds_budget"
                state = "预算耗尽"
                break

            entry = {
                "轮次": round_number,
                "状态": state,
                "本轮预算估算": round(estimated, 6),
                "记忆快照": json.loads(json.dumps(memory, ensure_ascii=False)),
            }
            if state == "检索":
                query = queries[min(tool_calls, len(queries) - 1)]
                call_id = f"call-{round_number}"
                observation = search_policy(query)
                tool_calls += 1
                spent += MODEL_COST + TOOL_COST
                entry["行动"] = {
                    "call_id": call_id,
                    "tool": "search_policy",
                    "arguments": {"query": query},
                }
                entry["观察"] = observation
                if not observation.get("ok"):
                    status, stop_reason, state = "tool_failed", "upstream_tool_failed", "失败"
                elif observation.get("fact") is None:
                    status, stop_reason, state = "needs_information", "missing_evidence", "待补充"
                elif (observation.get("fact") != query or not observation.get("source")
                      or observation.get("value") is None):
                    status, stop_reason, state = "validation_failed", "invalid_tool_evidence", "失败"
                else:
                    memory["facts"][observation["fact"]] = observation["value"]
                    memory["sources"][observation["fact"]] = observation["source"]
                    state = "验收" if all(key in memory["facts"] for key in REQUIRED_FACTS) else "检索"
            elif state == "验收":
                spent += MODEL_COST
                complete = all(key in memory["facts"] for key in REQUIRED_FACTS)
                candidate = (
                    f"住宿上限 {memory['facts']['住宿上限']} 元；"
                    f"{memory['facts']['发票要求']}；"
                    f"{memory['facts']['报销期限']}。"
                )
                entry["模型提议"] = candidate
                entry["宿主验收"] = {"证据齐全": complete, "必需事实": list(REQUIRED_FACTS)}
                if complete:
                    status = "completed"
                    stop_reason = "goal_verified"
                    answer = candidate
                    state = "完成"
                else:
                    status = "needs_information"
                    stop_reason = "missing_evidence"
                    state = "待补充"
            else:
                raise RuntimeError(f"未知状态：{state}")
            entry["累计成本"] = round(spent, 6)
            trace.append(entry)
            if status != "running":
                break
            if round_number == self.max_rounds:
                status = "max_steps_reached"
                stop_reason = "max_rounds_reached"
                state = "步数耗尽"

        return {
            "状态": state,
            "终止状态": status,
            "停止原因": stop_reason,
            "模型轮次": len(trace),
            "工具调用": tool_calls,
            "累计成本": round(spent, 6),
            "最终记忆": memory,
            "答复": answer,
            "轨迹": trace,
        }


def main():
    result = {
        "完整运行": BoundedAgent(max_rounds=4, max_cost=0.015).run(),
        "限制为一轮": BoundedAgent(max_rounds=1, max_cost=0.015).run(),
        "预算受限": BoundedAgent(max_rounds=4, max_cost=0.011).run(),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
