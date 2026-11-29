#!/usr/bin/env python3
"""离线评测四个任务：同时记录任务结果、工具正确性、步数和演示成本。"""

from __future__ import annotations

import json
import sys
from typing import Any, Callable

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8")

from agent_loop import run_agent
from rag_demo import run_demo as run_rag

# 演示单价，不是任何供应商报价；单位是“元/千 token”。
INPUT_PRICE_PER_K = 0.01
OUTPUT_PRICE_PER_K = 0.02


def exact_claim_check(answer: str, required: tuple[str, ...], forbidden: tuple[str, ...] = ()) -> bool:
    return all(claim in answer for claim in required) and not any(claim in answer for claim in forbidden)


def task_results() -> list[dict[str, Any]]:
    goal = "查询住宿上限、发票和期限，并计算两晚费用。"
    normal = run_agent(goal)
    capped = run_agent(goal, max_steps=2)
    invalid = run_agent(
        "只计算600*2，不查资料。",
        planner=lambda step, state: {
            "role": "assistant",
            "tool_calls": [{
                "id": "invalid-1", "type": "function",
                "function": {"name": "calculator", "arguments": '{"expression":"600*2","extra":true}'},
            }],
        } if step == 1 else {"role": "assistant", "content": "完成", "tool_calls": []},
    )
    rag = run_rag()
    rows = [
        {
            "id": "normal", "run": normal, "task_success": exact_claim_check(normal["answer"], ("600元", "增值税发票", "30日", "1200元")),
            "expected_tools": ["search_notes", "search_notes", "calculator"],
            "expected_arguments": [
                {"query": "差旅住宿上限"},
                {"query": "发票 报销 期限"},
                {"expression": "600*2"},
            ],
            "expected_results": [["travel-2026", "invoice-2026"], ["expense-2026", "invoice-2026"], 1200.0],
            "usage_k_tokens": (300, 120),
        },
        {
            "id": "step_cap", "run": capped, "task_success": False,
            "expected_tools": ["search_notes", "search_notes", "calculator"],
            "expected_arguments": [
                {"query": "差旅住宿上限"},
                {"query": "发票 报销 期限"},
                {"expression": "600*2"},
            ],
            "expected_results": [["travel-2026", "invoice-2026"], ["expense-2026", "invoice-2026"]],
            "usage_k_tokens": (180, 60),
        },
        {
            "id": "invalid_args", "run": invalid, "task_success": False,
            "expected_tools": ["calculator"], "expected_arguments": [{"expression": "600*2"}],
            "expected_results": [None],
            "usage_k_tokens": (80, 20),
        },
        {
            "id": "agentic_rag", "run": rag, "task_success": rag["status"] == "completed",
            "expected_tools": ["retrieve", "rewrite", "retrieve", "verify"],
            "expected_arguments": [
                {"query": "出差住酒店怎么报"},
                {"query": "差旅住宿报销"},
                {"query": "差旅住宿报销"},
                {"claims": ["住宿上限600元", "需要增值税发票", "行程结束后30日内提交"]},
            ],
            "expected_results": [True],
            "usage_k_tokens": (240, 100),
        },
    ]
    for row in rows:
        run = row["run"]
        if row["id"] == "agentic_rag":
            actual_tools = [item["action"] for item in run["trace"]]
            actual_arguments = [
                {"query": item["query"]} if item["action"] in {"retrieve", "rewrite"}
                else {"claims": [check["claim"] for check in item["checks"]]}
                for item in run["trace"]
            ]
            actual_results = [all(check["supported"] for check in run["trace"][-1]["checks"])]
        else:
            actual_tools = [item["tool"] for item in run.get("trace", [])]
            actual_arguments = [item.get("arguments") for item in run.get("trace", [])]
            actual_results = []
            for item in run.get("trace", []):
                result = item.get("observation", {}).get("result")
                actual_results.append([note["id"] for note in result]
                                      if item["tool"] == "search_notes" and isinstance(result, list)
                                      else result)
        row["actual_tools"] = actual_tools
        row["actual_arguments"] = actual_arguments
        row["actual_results"] = actual_results
        row["tool_exact"] = actual_tools == row["expected_tools"]
        row["arguments_exact"] = actual_arguments == row["expected_arguments"]
        row["tool_ok"] = all(item.get("ok", True) for item in run.get("trace", []))
        row["results_exact"] = actual_results == row["expected_results"]
        row["tool_correct"] = row["tool_exact"] and row["arguments_exact"] and row["tool_ok"] and row["results_exact"]
        row["steps"] = run["steps"] if "steps" in run else run["steps_used"]
        row["tool_calls"] = run.get("tool_calls", run.get("tool_calls_used", 0))
        input_k, output_k = row["usage_k_tokens"]
        row["cost"] = round(input_k * INPUT_PRICE_PER_K + output_k * OUTPUT_PRICE_PER_K, 6)
    return rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(rows)
    return {
        "tasks": count,
        "task_success": sum(row["task_success"] for row in rows),
        "task_success_rate": sum(row["task_success"] for row in rows) / count,
        "tool_sequence_exact": sum(row["tool_exact"] for row in rows),
        "tool_sequence_exact_rate": sum(row["tool_exact"] for row in rows) / count,
        "tool_correct": sum(row["tool_correct"] for row in rows),
        "tool_correct_rate": sum(row["tool_correct"] for row in rows) / count,
        "all_tools_ok": sum(row["tool_ok"] for row in rows),
        "mean_steps": sum(row["steps"] for row in rows) / count,
        "mean_tool_calls": sum(row["tool_calls"] for row in rows) / count,
        "total_demo_cost": round(sum(row["cost"] for row in rows), 6),
        "mean_demo_cost": round(sum(row["cost"] for row in rows) / count, 6),
    }


def main() -> None:
    print("价格假设=" + json.dumps({"input_per_k": INPUT_PRICE_PER_K, "output_per_k": OUTPUT_PRICE_PER_K, "unit": "元/千token"}, ensure_ascii=False, sort_keys=True))
    rows = task_results()
    for row in rows:
        print(row["id"] + "=" + json.dumps({
            "task_success": row["task_success"], "actual_tools": row["actual_tools"],
            "tool_sequence_exact": row["tool_exact"], "arguments_exact": row["arguments_exact"],
            "tool_correct": row["tool_correct"], "all_tools_ok": row["tool_ok"],
            "steps": row["steps"], "tool_calls": row["tool_calls"],
            "usage_k_tokens": row["usage_k_tokens"], "demo_cost": row["cost"],
        }, ensure_ascii=False, sort_keys=True))
    print("汇总=" + json.dumps(summarize(rows), ensure_ascii=False, sort_keys=True))
    print("说明：usage_k_tokens 是固定的千 token 演示数，不是真实 tokenizer 计数；单价是演算假设，不是 benchmark 或供应商报价。")


if __name__ == "__main__":
    main()
