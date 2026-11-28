#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""A small, inspectable Agent loop with safe local tools and an offline demo."""
from __future__ import annotations

import argparse
import ast
import json
import math
import operator
import sys
import time
from typing import Any, Callable

from api_messages import ApiError, post_json, prepare_request, printable_request

for output_stream in (sys.stdout, sys.stderr):
    if hasattr(output_stream, "reconfigure"):
        output_stream.reconfigure(encoding="utf-8")

SYSTEM_PROMPT = (
    "你是谨慎的中文助手。需要事实时调用工具；不要编造工具结果。"
    "只使用已提供的工具，任务完成后给出简短答案。"
)
NOTES = [
    {"id": "travel-1", "text": "差旅住宿上限为每晚600元，须提供增值税发票。"},
    {"id": "travel-2", "text": "市内交通凭发票实报，跨城交通需提前审批。"},
    {"id": "expense-1", "text": "报销须在行程结束后30日内提交，经主管审批后支付。"},
]
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "计算只含数字、加减乘除和括号的表达式",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string", "maxLength": 120}},
                "required": ["expression"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_notes",
            "description": "在内置的公司差旅与报销说明中做关键词检索",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "maxLength": 200},
                    "top_k": {"type": "integer", "minimum": 1, "maximum": 3},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
]
BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def safe_calculate(expression: str) -> float:
    if not isinstance(expression, str) or not expression.strip() or len(expression) > 120:
        raise ValueError("expression must be a non-empty string of at most 120 characters")
    tree = ast.parse(expression, mode="eval")

    def evaluate(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in {int, float}:
            if not math.isfinite(float(node.value)) or abs(node.value) > 1_000_000:
                raise ValueError("number is out of range")
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = evaluate(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, ast.BinOp) and type(node.op) in BINARY_OPERATORS:
            return float(BINARY_OPERATORS[type(node.op)](evaluate(node.left), evaluate(node.right)))
        raise ValueError("only numeric arithmetic is allowed")

    result = evaluate(tree)
    if not math.isfinite(result):
        raise ValueError("result is not finite")
    return result


def search_notes(query: str, top_k: int = 2) -> list[dict[str, str]]:
    if not isinstance(query, str) or not query.strip() or len(query) > 200:
        raise ValueError("query must be a non-empty string of at most 200 characters")
    if type(top_k) is not int or not 1 <= top_k <= 3:
        raise ValueError("top_k must be an integer from 1 to 3")
    terms = ["差旅", "住宿", "发票", "报销", "期限", "交通", "审批"]
    query_terms = {term for term in terms if term in query}
    scored = [
        (len(query_terms & {term for term in terms if term in note["text"]}), note)
        for note in NOTES
    ]
    matches = [note for score, note in sorted(scored, key=lambda item: -item[0]) if score > 0]
    return matches[:top_k]


TOOL_FUNCTIONS: dict[str, Callable[..., Any]] = {
    "calculator": safe_calculate,
    "search_notes": search_notes,
}
DEMO_CALLS = [
    ("search_notes", {"query": "差旅住宿上限"}),
    ("search_notes", {"query": "报销发票要求"}),
]
DEMO_ANSWER = "差旅住宿上限为每晚600元；须提供增值税发票，并在行程结束后30日内提交报销。"


def demo_message(step: int) -> dict[str, Any]:
    if step <= len(DEMO_CALLS):
        name, arguments = DEMO_CALLS[step - 1]
        return {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": f"demo-call-{step}",
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": json.dumps(arguments, ensure_ascii=False),
                    },
                }
            ],
        }
    return {"role": "assistant", "content": DEMO_ANSWER, "tool_calls": []}


def model_message(request: Any, timeout: float) -> dict[str, Any]:
    response = post_json(request, timeout)
    try:
        message = response["choices"][0]["message"]
    except (KeyError, IndexError, TypeError):
        raise ApiError("Chat Completions response did not contain a message") from None
    if not isinstance(message, dict) or not isinstance(message.get("tool_calls", []), list):
        raise ApiError("Chat Completions message schema is invalid")
    return message


def execute_tool(call: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    function = call.get("function", {})
    name = function.get("name") if isinstance(function, dict) else None
    raw_arguments = function.get("arguments", "{}") if isinstance(function, dict) else "{}"
    try:
        arguments = raw_arguments if isinstance(raw_arguments, dict) else json.loads(raw_arguments)
        if not isinstance(arguments, dict):
            raise ValueError("arguments must be an object")
        if name not in TOOL_FUNCTIONS:
            raise ValueError("unknown tool")
        result = TOOL_FUNCTIONS[name](**arguments)
        observation = {"ok": True, "result": result}
    except (ValueError, TypeError, SyntaxError, RecursionError, ZeroDivisionError, OverflowError) as error:
        observation = {"ok": False, "error": str(error)}
    trace = {"tool": name, "arguments": arguments if "arguments" in locals() else {}, "ok": observation["ok"]}
    return observation, trace


def run_agent(task: str, model: str, max_steps: int, timeout: float, demo: bool, dry_run: bool) -> dict[str, Any]:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task},
    ]
    trace: list[dict[str, Any]] = []
    answer = ""
    status = "max_steps_reached"
    steps_used = 0
    # The loop is intentionally small: decide -> validate/execute -> observe -> repeat.
    for step in range(1, max_steps + 1):
        steps_used = step
        started = time.perf_counter()
        if demo:
            message = demo_message(step)
        else:
            request = prepare_request(
                "chat", model, messages, max_tokens=512, tools=TOOLS, dry_run=dry_run
            )
            if dry_run:
                print(json.dumps(printable_request(request), ensure_ascii=False, indent=2))
                return {"status": "dry_run", "answer": "", "trace": []}
            message = model_message(request, timeout)
        calls = message.get("tool_calls", [])
        if any(not isinstance(call, dict) for call in calls):
            status = "invalid_tool_call"
            break
        messages.append({"role": "assistant", "content": message.get("content") or "", "tool_calls": calls})
        if not calls:
            answer = str(message.get("content") or "").strip()
            status = "completed" if answer else "empty_response"
            break
        for call in calls:
            if not isinstance(call, dict):
                continue
            observation, tool_trace = execute_tool(call)
            tool_trace.update({"step": step, "latency_ms": round((time.perf_counter() - started) * 1000, 2)})
            trace.append(tool_trace)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.get("id", ""),
                    "content": json.dumps(observation, ensure_ascii=False),
                }
            )
    return {"status": status, "answer": answer, "trace": trace, "steps_used": steps_used}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--demo", action="store_true", help="offline scripted tool calls; no API key")
    mode.add_argument("--dry-run", action="store_true", help="print the first redacted request; no network")
    parser.add_argument("--task", default="查询差旅住宿上限、发票要求和报销期限。")
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--max-steps", type=int, default=6)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--trace", action="store_true", help="print tool metadata, never API keys")
    args = parser.parse_args()
    if args.max_steps <= 0 or args.timeout <= 0:
        parser.error("--max-steps and --timeout must be positive")
    result = run_agent(
        args.task, args.model, args.max_steps, args.timeout, args.demo, args.dry_run
    )
    if result["status"] != "dry_run":
        print(f"status={result['status']} model_steps={result['steps_used']}")
        print(f"tool_calls={len(result['trace'])}")
        print(result["answer"] or "No final answer; inspect the stop reason.")
        if args.trace:
            print("trace=" + json.dumps(result["trace"], ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except ApiError as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1) from None
