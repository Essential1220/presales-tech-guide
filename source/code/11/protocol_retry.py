#!/usr/bin/env python3
"""离线核对消息信封、SSE 拼接、错误分类、退避和时间上限。"""

from __future__ import annotations

import asyncio
import io
import json
import sys
from dataclasses import dataclass
from typing import Any, Callable

from agent_loop import tool_descriptors


def validate_tool_messages(messages: list[dict[str, Any]]) -> None:
    """只校验调用配对；不替代参数 Schema、资源授权或整个消息 API。"""
    pending: set[str] = set()
    seen: set[str] = set()
    for message in messages:
        if message.get("role") == "tool":
            call_id = message.get("tool_call_id")
            if call_id not in pending:
                raise ValueError("工具结果孤立、重复或关联错误")
            pending.remove(call_id)
            continue
        if pending:
            raise ValueError("本轮工具结果尚未全部回填")
        for call in message.get("tool_calls", []):
            call_id = call.get("id")
            if message.get("role") != "assistant" or not isinstance(call_id, str) or not call_id:
                raise ValueError("只有 assistant 能提出带有效 id 的调用")
            if call_id in seen:
                raise ValueError("调用 id 重复")
            pending.add(call_id)
            seen.add(call_id)
    if pending:
        raise ValueError("缺少工具结果")


async def async_batch(operations: dict[str, Callable], timeout: float) -> dict[str, Any]:
    """协作式异步只读算例：共享总时限，保留完成项，取消并等待未完成项。"""
    if timeout <= 0 or not operations:
        raise ValueError("需提供操作与正数总时限")

    async def run(operation):
        try:
            return {"ok": True, "result": await operation()}
        except Exception as error:
            return {"ok": False, "error": type(error).__name__}

    tasks = {key: asyncio.create_task(run(operation)) for key, operation in operations.items()}
    try:
        _, pending = await asyncio.wait(tasks.values(), timeout=timeout)
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        return {
            key: {"ok": False, "error": "deadline_exceeded"} if task in pending else task.result()
            for key, task in tasks.items()
        }
    finally:
        for task in tasks.values():
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks.values(), return_exceptions=True)


def consume_complete_text_stream(text: str) -> tuple[str, dict[str, Any] | None, bool]:
    """单候选纯文本验收；旧 consume_chat_stream 仅表示传输结束。"""
    terminal = None
    for event, data in iter_sse(text):
        if event == "[DONE]":
            break
        if data.get("error"):
            raise ValueError("上游流式错误")
        for choice in data.get("choices", []):
            if choice.get("index", 0) != 0 or choice.get("delta", {}).get("tool_calls"):
                raise ValueError("本纯文本算例不接收多候选或工具参数流")
            if terminal is not None:
                raise ValueError("候选结束后仍收到候选数据")
            if choice.get("finish_reason") is not None:
                terminal = choice["finish_reason"]
    answer, usage, transport_done = consume_chat_stream(text)
    return answer, usage, transport_done and terminal == "stop"

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8")


def chat_envelope() -> dict[str, Any]:
    return {
        "model": "demo-model",
        "stream": False,
        "messages": [
            {"role": "system", "content": "需要制度时调用工具。"},
            {"role": "user", "content": "两晚住宿费上限是多少？"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call-1", "type": "function",
                    "function": {"name": "search_notes", "arguments": '{"query":"住宿上限"}'},
                }],
            },
            {"role": "tool", "tool_call_id": "call-1", "content": '{"ok":true,"nightly_cap":600}'},
            {"role": "assistant", "content": "", "tool_calls": [{
                "id": "call-2", "type": "function",
                "function": {"name": "calculator", "arguments": '{"expression":"600*2"}'},
            }]},
            {"role": "tool", "tool_call_id": "call-2", "content": '{"ok":true,"result":1200.0}'},
        ],
        "tools": tool_descriptors(),
    }


def iter_sse(text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    event_name = ""
    data_lines: list[str] = []
    for raw in io.StringIO(text):
        line = raw.rstrip("\r\n")
        if not line:
            if data_lines:
                data = "\n".join(data_lines)
                if data == "[DONE]":
                    events.append(("[DONE]", {}))
                else:
                    events.append((event_name or "message", json.loads(data)))
                event_name, data_lines = "", []
            continue
        field, _, value = line.partition(":")
        if value.startswith(" "):
            value = value[1:]
        if field == "event":
            event_name = value
        elif field == "data":
            data_lines.append(value)
    if data_lines:
        raise ValueError("SSE 末尾缺少空行，最后一条事件不完整")
    return events


def consume_chat_stream(text: str) -> tuple[str, dict[str, Any] | None, bool]:
    chunks: list[str] = []
    usage = None
    finished = False
    for event, data in iter_sse(text):
        if event == "[DONE]":
            finished = True
            break
        choice = (data.get("choices") or [{}])[0]
        delta = choice.get("delta") or {}
        content = delta.get("content")
        if content:
            chunks.append(content)
        if data.get("usage"):
            usage = data["usage"]
    return "".join(chunks), usage, finished


def retryable(status: int | None, error_type: str | None = None) -> bool:
    if error_type in {"timeout", "connection"}:
        return True
    return status == 408 or status == 429 or (status is not None and 500 <= status <= 599)


def backoff_delays(retries: int, base: float = 0.25, cap: float = 2.0) -> list[float]:
    return [min(cap, base * (2 ** attempt)) for attempt in range(retries)]


@dataclass
class FakeClock:
    now: float = 0.0

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def call_with_retry(
    operation: Callable[[], str],
    *,
    retries: int,
    clock: FakeClock,
    deadline: float,
    per_call_timeout: float,
    read_only: bool,
) -> dict[str, Any]:
    attempts = 0
    delays = backoff_delays(retries)
    for attempt in range(retries + 1):
        if clock.now >= deadline:
            return {"ok": False, "attempts": attempts, "delays": delays[:attempt], "status": "deadline_exceeded"}
        if clock.now + per_call_timeout > deadline:
            return {"ok": False, "attempts": attempts, "delays": delays[:attempt], "status": "timeout_budget_exceeded"}
        attempts += 1
        try:
            clock.now += per_call_timeout
            return {"ok": True, "value": operation(), "attempts": attempts, "delays": delays[:attempt], "status": "completed"}
        except TimeoutError:
            if not read_only:
                return {"ok": False, "attempts": attempts, "delays": delays[:attempt], "status": "needs_reconciliation"}
            if attempt == retries:
                return {"ok": False, "attempts": attempts, "delays": delays[:attempt], "status": "retries_exhausted"}
            delay = delays[attempt]
            if clock.now + delay >= deadline:
                return {"ok": False, "attempts": attempts, "delays": delays[:attempt], "status": "deadline_exceeded"}
            clock.sleep(delay)
    raise AssertionError("不可到达")


class FlakyRead:
    def __init__(self, failures: int) -> None:
        self.failures = failures
        self.calls = 0

    def __call__(self) -> str:
        self.calls += 1
        if self.calls <= self.failures:
            raise TimeoutError("模拟超时")
        return "查询成功"


def redact(value: Any, secrets: tuple[str, ...] = ("sk-demo-secret",)) -> Any:
    if isinstance(value, dict):
        return {key: "<redacted>" if key.lower() in {"authorization", "x-api-key"} else redact(item, secrets) for key, item in value.items()}
    if isinstance(value, list):
        return [redact(item, secrets) for item in value]
    if isinstance(value, str):
        for secret in secrets:
            value = value.replace(secret, "<redacted>")
    return value


def main() -> None:
    envelope = chat_envelope()
    validate_tool_messages(envelope["messages"])
    paired = [message["tool_call_id"] for message in envelope["messages"] if message["role"] == "tool"]
    print("消息数=" + str(len(envelope["messages"])))
    print("消息角色=" + ",".join(message["role"] for message in envelope["messages"]))
    print("工具结果配对=" + json.dumps(paired, ensure_ascii=False))
    sse = "\n".join([
        'data: {"choices":[{"delta":{"content":"住宿"}}]}',
        "",
        'data: {"choices":[{"delta":{"content":"上限"}}]}',
        "",
        'data: {"choices":[{"delta":{"content":"600元。"}}]}',
        "",
        'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}',
        "",
        'data: {"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":7}}',
        "",
        "data: [DONE]",
        "",
        "",
    ])
    text, usage, finished = consume_complete_text_stream(sse)
    print("流式结果=" + json.dumps({"text": text, "usage": usage, "finished": finished}, ensure_ascii=False, sort_keys=True))
    print("重试分类=" + json.dumps({str(code): retryable(code) for code in (400, 401, 404, 408, 429, 503)}, sort_keys=True))
    print("退避序列=" + json.dumps(backoff_delays(4)))
    print("重试配置=" + json.dumps({"retries": 3, "per_call_timeout": 0.1, "read_deadline": 2.0, "limited_deadline": 0.5}, sort_keys=True))
    clock = FakeClock()
    read = FlakyRead(failures=2)
    result = call_with_retry(read, retries=3, clock=clock, deadline=2.0, per_call_timeout=0.1, read_only=True)
    print("只读重试=" + json.dumps({**result, "elapsed": clock.now, "operation_calls": read.calls}, ensure_ascii=False, sort_keys=True))
    unsafe_clock = FakeClock()
    unsafe = call_with_retry(FlakyRead(failures=1), retries=3, clock=unsafe_clock, deadline=2.0, per_call_timeout=0.1, read_only=False)
    print("写操作超时=" + json.dumps(unsafe, ensure_ascii=False, sort_keys=True))
    limited_clock = FakeClock()
    limited = call_with_retry(FlakyRead(failures=3), retries=3, clock=limited_clock, deadline=0.5, per_call_timeout=0.1, read_only=True)
    print("总时限=" + json.dumps({**limited, "elapsed": round(limited_clock.now, 2)}, ensure_ascii=False, sort_keys=True))
    raw_error = {"authorization": "Bearer sk-demo-secret", "message": "upstream failed; token=sk-demo-secret"}
    print("脱敏=" + json.dumps(redact(raw_error), ensure_ascii=False, sort_keys=True))
    print("说明：FakeClock 只推进虚拟时间，不 sleep；未发送 HTTP 请求。")


if __name__ == "__main__":
    main()
