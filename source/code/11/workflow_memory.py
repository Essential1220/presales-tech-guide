#!/usr/bin/env python3
"""离线比较固定工作流与可重规划流程，并演示外部状态和上下文压缩。"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8")

from agent_loop import make_call, observations_of, safe_calculate, search_notes


def execute_intent(call: dict[str, Any]) -> dict[str, Any]:
    function = call["function"]
    if function["name"] == "search_notes":
        return {"ok": True, "result": search_notes(**json.loads(function["arguments"]))}
    if function["name"] == "calculator":
        return {"ok": True, "result": safe_calculate(**json.loads(function["arguments"]))}
    raise ValueError("未知工具")


def fixed_workflow() -> dict[str, Any]:
    """代码写死三步；第一次检索为空也进入下一步，不会改写查询。"""
    trace = []
    calls = [
        make_call("fixed-1", "search_notes", {"query": "酒店"}),
        make_call("fixed-2", "calculator", {"expression": "600*2"}),
    ]
    for call in calls:
        observation = execute_intent(call)
        trace.append({"tool": call["function"]["name"], "observation": observation})
    evidence = trace[0]["observation"]["result"]
    return {
        "mode": "fixed",
        "model_steps": 3,
        "tool_calls": len(trace),
        "status": "insufficient_evidence" if not evidence else "completed",
        "replans": 0,
        "answer": "未找到适用制度，不能给出金额。" if not evidence else "1200元",
        "trace": trace,
    }


def planned_run() -> dict[str, Any]:
    """规则模拟规划器：观察为空时改查询，再检索、计算、回答。"""
    state: dict[str, Any] = {"trace": [], "messages": [], "replans": 0}
    calls = [
        make_call("plan-1", "search_notes", {"query": "酒店"}),
        make_call("plan-2", "search_notes", {"query": "住宿上限"}),
        make_call("plan-3", "search_notes", {"query": "发票 报销 期限"}),
        make_call("plan-4", "calculator", {"expression": "600*2"}),
    ]
    for call in calls:
        observation = execute_intent(call)
        state["trace"].append({"tool": call["function"]["name"], "ok": True, "observation": observation})
        if call["id"] == "plan-1" and not observation["result"]:
            state["replans"] += 1
            state["messages"].append({"role": "system", "content": "上一轮无结果；改用制度中的术语，不猜金额。"})
    notes = [note for item in state["trace"] if item["tool"] == "search_notes" for note in item["observation"]["result"]]
    ids = sorted({note["id"] for note in notes})
    total = observations_of(state, "calculator")[0]["observation"]["result"]
    return {
        "mode": "planned",
        "model_steps": 5,
        "tool_calls": len(calls),
        "status": "completed",
        "replans": state["replans"],
        "answer": f"两晚住宿费上限{total:g}元；依据：[{ '、'.join(ids) }]。",
        "evidence_ids": ids,
        "trace": state["trace"],
    }


class StateStore:
    """原子写入 JSON，模拟模型之外的持久状态；不是数据库产品。"""

    def __init__(self, root: Path) -> None:
        self.path = root / "agent_state.json"
        self.root = root

    def save(self, state: dict[str, Any]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(self.path)

    def load(self) -> dict[str, Any]:
        return json.loads(self.path.read_text(encoding="utf-8"))


def reduce_state(left: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    """普通字段覆盖，events 追加；对应 LangGraph reducer 的最小比喻。"""
    merged = dict(left)
    for key, value in update.items():
        if key == "events":
            merged[key] = left.get(key, []) + value
        else:
            merged[key] = value
    return merged


def compact_messages(messages: list[dict[str, Any]], keep_recent: int = 2) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """保留系统/用户任务与最近工具观察，其余压成宿主摘要。"""
    prefix_length = 0
    while prefix_length < len(messages) and messages[prefix_length]["role"] in {"system", "user"}:
        prefix_length += 1
    head = messages[:prefix_length]
    if type(keep_recent) is not int or keep_recent < 1:
        raise ValueError("keep_recent 必须为正整数")
    boundary = max(len(head), len(messages) - keep_recent)
    # 一轮多调用必须整体保留，不能让截断后的上下文从孤立 tool 消息开始。
    while boundary > len(head) and messages[boundary]["role"] == "tool":
        boundary -= 1
    recent = messages[boundary:]
    old = messages[len(head):boundary]
    tool_ids = [message.get("tool_call_id") for message in old if message["role"] == "tool"]
    summary = {"role": "system", "content": f"宿主摘要：较早消息{len(old)}条；工具结果 id={tool_ids}；金额结论仍由最近观察支持。"}
    return head + [summary] + recent, {"before": len(messages), "after": len(head) + 1 + len(recent), "summarized": len(old)}


def main() -> None:
    fixed, planned = fixed_workflow(), planned_run()
    for result in (fixed, planned):
        print(result["mode"] + "=" + json.dumps({
            "status": result["status"], "model_steps": result["model_steps"],
            "tool_calls": result["tool_calls"], "replans": result["replans"], "answer": result["answer"],
        }, ensure_ascii=False, sort_keys=True))
    with TemporaryDirectory() as temporary:
        store = StateStore(Path(temporary))
        durable = {
            "task_id": "travel-2-nights",
            "goal": "计算两晚住宿费上限",
            "evidence_ids": planned["evidence_ids"],
            "completed_steps": ["检索制度", "核对发票", "计算金额"],
            "budget": {"model_steps": 5, "tool_calls": 4},
            "business_result": None,
        }
        store.save(durable)
        restored = StateStore(Path(temporary)).load()
        print("状态字段=" + json.dumps(sorted(durable), ensure_ascii=False))
    print("外部状态恢复=" + json.dumps(restored, ensure_ascii=False, sort_keys=True))
    state = {"status": "running", "events": ["开始"]}
    state = reduce_state(state, {"status": "retrieved", "events": ["检索完成"]})
    state = reduce_state(state, {"events": ["计算完成"]})
    print("状态归并=" + json.dumps(state, ensure_ascii=False, sort_keys=True))
    messages = [{"role": "system", "content": "只依据证据回答"}, {"role": "user", "content": "两晚多少钱"}]
    for index in range(6):
        messages.extend([
            {"role": "assistant", "content": "", "tool_calls": [
                make_call(f"call-{index + 1}", "search_notes", {"query": "住宿"})
            ]},
            {"role": "tool", "tool_call_id": f"call-{index + 1}", "content": f"观察{index + 1}"},
        ])
    compacted, counts = compact_messages(messages)
    print("上下文压缩=" + json.dumps({**counts, "roles": [message["role"] for message in compacted]}, ensure_ascii=False, sort_keys=True))
    print("说明：规划器是固定规则，不证明语言模型会规划；JSON 状态不是 LangGraph 运行时。")


if __name__ == "__main__":
    main()
