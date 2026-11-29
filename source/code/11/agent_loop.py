#!/usr/bin/env python3
"""离线最小 Agent：模型脚本只提出调用，宿主校验后执行并回填观察。"""

from __future__ import annotations

import ast
from copy import deepcopy
import json
import math
import operator
import sys
from dataclasses import dataclass
from typing import Any, Callable

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8")

NOTES = [
    {
        "id": "travel-2026",
        "text": "差旅住宿费上限为每晚600元。",
        "terms": ["差旅", "住宿", "上限"],
        "acl": ["employee"],
        "fields": {"nightly_cap": 600, "currency": "CNY"},
    },
    {
        "id": "invoice-2026",
        "text": "住宿费须提供增值税发票。",
        "terms": ["住宿", "发票", "增值税"],
        "acl": ["employee"],
        "fields": {"invoice": "增值税发票"},
    },
    {
        "id": "expense-2026",
        "text": "报销须在行程结束后30日内提交。",
        "terms": ["报销", "期限", "30日"],
        "acl": ["employee"],
        "fields": {"deadline_days": 30},
    },
]

CALCULATOR_SCHEMA = {
    "type": "object",
    "properties": {
        "expression": {"type": "string", "minLength": 1, "maxLength": 80}
    },
    "required": ["expression"],
    "additionalProperties": False,
}
SEARCH_SCHEMA = {
    "type": "object",
    "properties": {
        "query": {"type": "string", "minLength": 1, "maxLength": 120},
        "top_k": {"type": "integer", "minimum": 1, "maximum": 3},
    },
    "required": ["query"],
    "additionalProperties": False,
}


def validate_schema(value: Any, schema: dict[str, Any], path: str = "$") -> None:
    """校验本书用到的 JSON Schema 子集；不冒充完整 JSON Schema 实现。"""
    kind = schema.get("type")
    if kind == "object":
        if not isinstance(value, dict):
            raise ValueError(f"{path} 必须是对象")
        properties = schema.get("properties", {})
        required = schema.get("required", [])
        missing = [key for key in required if key not in value]
        if missing:
            raise ValueError(f"{path} 缺少字段：{', '.join(missing)}")
        if schema.get("additionalProperties") is False:
            extra = [key for key in value if key not in properties]
            if extra:
                raise ValueError(f"{path} 含有未声明字段：{', '.join(extra)}")
        for key, item in value.items():
            if key in properties:
                validate_schema(item, properties[key], f"{path}.{key}")
    elif kind == "string":
        if not isinstance(value, str):
            raise ValueError(f"{path} 必须是字符串")
        if len(value) < schema.get("minLength", 0):
            raise ValueError(f"{path} 长度小于下限")
        if len(value) > schema.get("maxLength", math.inf):
            raise ValueError(f"{path} 长度超过上限")
    elif kind == "integer":
        if type(value) is not int:
            raise ValueError(f"{path} 必须是整数，布尔值不算")
        if value < schema.get("minimum", -math.inf):
            raise ValueError(f"{path} 小于下限")
        if value > schema.get("maximum", math.inf):
            raise ValueError(f"{path} 大于上限")
    elif kind == "number":
        if type(value) not in {int, float} or not math.isfinite(value):
            raise ValueError(f"{path} 必须是有限数值")
    elif kind == "boolean":
        if type(value) is not bool:
            raise ValueError(f"{path} 必须是布尔值")
    elif kind is not None:
        raise ValueError(f"不支持的 schema 类型：{kind}")


def strict_json_loads(raw: str) -> Any:
    def reject_constant(token: str) -> None:
        raise ValueError(f"不允许非有限 JSON 数：{token}")

    return json.loads(raw, parse_constant=reject_constant)


BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def safe_calculate(expression: str) -> float:
    tree = ast.parse(expression, mode="eval")

    def evaluate(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in {int, float}:
            number = float(node.value)
            if not math.isfinite(number) or abs(number) > 1_000_000:
                raise ValueError("数值超出范围")
            return number
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = evaluate(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, ast.BinOp) and type(node.op) in BINARY_OPERATORS:
            left, right = evaluate(node.left), evaluate(node.right)
            if isinstance(node.op, ast.Div) and right == 0:
                raise ZeroDivisionError("除数不能为 0")
            return float(BINARY_OPERATORS[type(node.op)](left, right))
        raise ValueError("只允许数字、括号、加减乘除和正负号")

    result = evaluate(tree)
    if not math.isfinite(result) or abs(result) > 1_000_000_000:
        raise ValueError("计算结果超出范围")
    return result


def search_notes(query: str, top_k: int = 2, role: str = "employee") -> list[dict[str, Any]]:
    query_terms = {term for term in ("差旅", "住宿", "上限", "发票", "增值税", "报销", "期限") if term in query}
    ranked = []
    for note in NOTES:
        if role not in note["acl"]:
            continue
        hits = query_terms & set(note["terms"])
        if hits:
            ranked.append((len(hits), note["id"], {**note, "score": len(hits)}))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    return [item[2] for item in ranked[:top_k]]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    schema: dict[str, Any]
    handler: Callable[..., Any]
    read_only: bool = True


TOOLS: dict[str, ToolSpec] = {
    "calculator": ToolSpec("calculator", "计算数字算术表达式", CALCULATOR_SCHEMA, safe_calculate),
    "search_notes": ToolSpec("search_notes", "检索员工可读的差旅与报销说明", SEARCH_SCHEMA, search_notes),
}


def tool_descriptors() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.schema,
            },
        }
        for tool in TOOLS.values()
    ]


def execute_call(call: dict[str, Any], role: str = "employee") -> tuple[dict[str, Any], dict[str, Any]]:
    """返回（工具观察，审计轨迹）。任何拒绝都发生在真正执行之前。"""
    function = call.get("function") if isinstance(call, dict) else None
    name = function.get("name") if isinstance(function, dict) else None
    raw_arguments = function.get("arguments", "{}") if isinstance(function, dict) else "{}"
    arguments: Any = None
    try:
        if not isinstance(raw_arguments, str):
            raise ValueError("arguments 必须是 JSON 字符串")
        arguments = strict_json_loads(raw_arguments)
        tool = TOOLS.get(name)
        if tool is None:
            raise ValueError("未知工具")
        validate_schema(arguments, tool.schema)
        result = tool.handler(role=role, **arguments) if tool.name == "search_notes" else tool.handler(**arguments)
        observation = {"ok": True, "result": result}
    except (json.JSONDecodeError, ValueError, TypeError, SyntaxError, ZeroDivisionError, OverflowError, RecursionError) as error:
        observation = {"ok": False, "error": str(error)}
    trace = {
        "id": call.get("id") if isinstance(call, dict) else None,
        "tool": name,
        "arguments": arguments,
        "ok": observation["ok"],
    }
    return observation, trace


def make_call(call_id: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
    }


def observations_of(state: dict[str, Any], tool: str) -> list[dict[str, Any]]:
    return [item for item in state["trace"] if item["tool"] == tool and item["ok"]]


def compose_answer(state: dict[str, Any]) -> str:
    notes = [note for item in observations_of(state, "search_notes") for note in item["observation"]["result"]]
    by_id = {note["id"]: note for note in notes}
    travel = by_id["travel-2026"]["fields"]
    invoice = by_id["invoice-2026"]["fields"]
    expense = by_id["expense-2026"]["fields"]
    total = observations_of(state, "calculator")[0]["observation"]["result"]
    return (
        f"住宿上限为每晚{travel['nightly_cap']}元；须提供{invoice['invoice']}；"
        f"报销须在行程结束后{expense['deadline_days']}日内提交。"
        f"两晚住宿费上限为{total:g}元。依据：[travel-2026]、[invoice-2026]、[expense-2026]。"
    )


def scripted_model(step: int, state: dict[str, Any]) -> dict[str, Any]:
    """固定脚本模拟模型；它只生成意图，不接触工具。"""
    seen_notes = {
        note["id"]
        for item in observations_of(state, "search_notes")
        for note in item["observation"]["result"]
    }
    if "travel-2026" not in seen_notes:
        return {"role": "assistant", "tool_calls": [make_call(f"call-{step}", "search_notes", {"query": "差旅住宿上限"})]}
    if not {"invoice-2026", "expense-2026"}.issubset(seen_notes):
        return {"role": "assistant", "tool_calls": [make_call(f"call-{step}", "search_notes", {"query": "发票 报销 期限"})]}
    if not observations_of(state, "calculator"):
        return {"role": "assistant", "tool_calls": [make_call(f"call-{step}", "calculator", {"expression": "600*2"})]}
    return {"role": "assistant", "content": compose_answer(state), "tool_calls": []}


def run_agent(
    goal: str,
    *,
    planner: Callable[[int, dict[str, Any]], dict[str, Any]] = scripted_model,
    max_steps: int = 6,
    max_tool_calls: int = 4,
    role: str = "employee",
) -> dict[str, Any]:
    if max_steps < 1 or max_tool_calls < 1:
        raise ValueError("max_steps 和 max_tool_calls 必须为正整数")
    state: dict[str, Any] = {
        "goal": goal,
        "messages": [
            {"role": "system", "content": "需要事实时先调用工具；工具结果才是证据。"},
            {"role": "user", "content": goal},
        ],
        "trace": [],
        "steps_used": 0,
        "tool_calls_used": 0,
        "status": "max_steps_reached",
        "stop_reason": "模型轮次上限",
        "answer": "",
    }
    for step in range(1, max_steps + 1):
        state["steps_used"] = step
        try:
            message = deepcopy(planner(step, deepcopy(state)))
        except Exception as error:  # 教学宿主必须把模型侧异常变成停止状态
            state.update(status="model_error", stop_reason=f"模型步骤异常：{type(error).__name__}")
            break
        if not isinstance(message, dict) or not isinstance(message.get("tool_calls", []), list):
            state.update(status="invalid_model_output", stop_reason="模型输出结构不合法")
            break
        calls = message.get("tool_calls", [])
        if any(not isinstance(call, dict) for call in calls):
            state.update(status="invalid_tool_call", stop_reason="工具调用不是对象")
            break
        call_ids = [call.get("id") for call in calls]
        previous_ids = {item.get("id") for item in state["trace"]}
        if any(not isinstance(call_id, str) or not call_id for call_id in call_ids):
            state.update(status="invalid_tool_call", stop_reason="工具调用缺少有效 id")
            break
        if len(set(call_ids)) != len(call_ids) or previous_ids.intersection(call_ids):
            state.update(status="invalid_tool_call", stop_reason="工具调用 id 重复")
            break
        # 整批预留预算，不能执行半批后留下没有结果的 tool_call_id。
        if len(calls) > max_tool_calls - state["tool_calls_used"]:
            state.update(status="tool_budget_reached", stop_reason="剩余工具预算不足以执行本轮整批调用")
            break
        content = message.get("content")
        if not calls:
            if content is None:
                state.update(status="empty_response", stop_reason="模型最终答复为空")
                break
            if not isinstance(content, str):
                state.update(status="invalid_model_output", stop_reason="模型最终答复必须是字符串")
                break
            answer = content.strip()
            state["messages"].append({"role": "assistant", "content": answer, "tool_calls": []})
            state.update(answer=answer, status="completed" if answer else "empty_response", stop_reason="模型给出最终答复")
            break
        state["messages"].append({"role": "assistant", "content": content, "tool_calls": calls})
        for call in calls:
            if state["tool_calls_used"] >= max_tool_calls:
                state.update(status="tool_budget_reached", stop_reason="工具调用次数上限")
                break
            state["tool_calls_used"] += 1
            observation, trace = execute_call(call, role)
            trace["step"] = step
            state["trace"].append(trace)
            state["messages"].append(
                {
                    "role": "tool",
                    "tool_call_id": call.get("id"),
                    "content": json.dumps(observation, ensure_ascii=False),
                }
            )
            # 轨迹同时保存观察，便于宿主验收与评测，不只依赖聊天文本。
            state["trace"][-1]["observation"] = observation
        if state["status"] == "tool_budget_reached":
            break
    return state


def main() -> None:
    print("内置说明数=" + str(len(NOTES)))
    print("工具Schema=" + json.dumps(tool_descriptors(), ensure_ascii=False, sort_keys=True))
    goal = "查询差旅住宿上限、发票要求和报销期限，并计算两晚住宿费上限。"
    completed = run_agent(goal)
    print("完整运行：" + json.dumps({
        "status": completed["status"],
        "model_steps": completed["steps_used"],
        "tool_calls": completed["tool_calls_used"],
        "answer": completed["answer"],
        "trace": [
            {"step": item["step"], "tool": item["tool"], "arguments": item["arguments"], "ok": item["ok"]}
            for item in completed["trace"]
        ],
    }, ensure_ascii=False, sort_keys=True))
    limited = run_agent(goal, max_steps=3)
    print("轮次上限：" + json.dumps({
        "status": limited["status"], "model_steps": limited["steps_used"],
        "tool_calls": limited["tool_calls_used"], "answer": limited["answer"],
    }, ensure_ascii=False, sort_keys=True))
    bad = make_call("bad-1", "calculator", {"expression": "600*2", "extra": True})
    observation, trace = execute_call(bad)
    print("非法参数：" + json.dumps({"observation": observation, "trace": trace}, ensure_ascii=False, sort_keys=True))
    print("边界说明：固定脚本不是模型能力测试；搜索是本地关键词规则，计算器不是任意 Python 执行器。")


if __name__ == "__main__":
    main()
