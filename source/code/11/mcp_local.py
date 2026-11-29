#!/usr/bin/env python3
"""用标准库实现 MCP 2025-06-18 的最小 stdio 教学子集。"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, BinaryIO, TextIO

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8")

PROTOCOL_VERSION = "2025-06-18"
SERVER_INFO = {"name": "local-calculator", "version": "1.0.0"}
INPUT_SCHEMA = {
    "type": "object",
    "properties": {"expression": {"type": "string", "minLength": 1, "maxLength": 80}},
    "required": ["expression"],
    "additionalProperties": False,
}
OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {"result": {"type": "number"}},
    "required": ["result"],
    "additionalProperties": False,
}


def rpc_error(request_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


def rpc_result(request_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def calculate(expression: Any) -> float:
    """只接受一个数字除法示例，避免把教学 Server 变成任意代码执行器。"""
    if not isinstance(expression, str) or len(expression) > 80:
        raise ValueError("expression 必须是长度不超过 80 的字符串")
    parts = expression.split("/")
    if len(parts) != 2:
        raise ValueError("本教学工具只支持 a/b")
    try:
        numerator, denominator = float(parts[0]), float(parts[1])
    except ValueError:
        raise ValueError("a 和 b 必须是数字") from None
    if not math.isfinite(numerator) or not math.isfinite(denominator):
        raise ValueError("输入必须是有限数")
    if denominator == 0:
        raise ZeroDivisionError("除数不能为 0")
    result = numerator / denominator
    if result != result or result in {float("inf"), float("-inf")}:
        raise ValueError("结果不是有限数")
    return result


class LocalMCPServer:
    def __init__(self) -> None:
        self.initialize_received = False
        self.initialized = False

    def handle(self, message: Any) -> dict[str, Any] | None:
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            return rpc_error(None, -32600, "Invalid Request")
        method = message.get("method")
        has_id = "id" in message
        request_id = message.get("id")
        if has_id and (type(request_id) not in {int, str} or isinstance(request_id, bool)):
            return rpc_error(None, -32600, "Invalid Request")
        if not isinstance(method, str):
            return rpc_error(request_id if has_id else None, -32600, "Invalid Request")

        if method == "initialize":
            if not has_id:
                return None
            params = message.get("params", {})
            if not isinstance(params, dict):
                return rpc_error(request_id, -32602, "Invalid params")
            requested = params.get("protocolVersion")
            if not isinstance(requested, str):
                return rpc_error(request_id, -32602, "protocolVersion must be a string")
            if not isinstance(params.get("capabilities"), dict) or not isinstance(params.get("clientInfo"), dict):
                return rpc_error(request_id, -32602, "capabilities and clientInfo are required")
            self.initialize_received = True
            # 本教学 Server 只支持一个版本；请求其他版本时仍按规范返回它支持的版本。
            return rpc_result(request_id, {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": True}},
                "serverInfo": SERVER_INFO,
                "instructions": "只提供本地除法计算；不访问网络或文件。",
            })

        if method == "notifications/initialized":
            if has_id:
                return rpc_error(request_id, -32600, "initialized must be a notification")
            if self.initialize_received:
                self.initialized = True
            return None

        if method == "ping":
            return rpc_result(request_id, {}) if has_id else None

        if not has_id:
            return None  # 合法通知无论是否初始化，都不应产生响应。
        if not self.initialized:
            return rpc_error(request_id, -32002, "Server not initialized")

        if method == "tools/list":
            if not has_id:
                return None
            return rpc_result(request_id, {"tools": [{
                "name": "divide",
                "description": "计算两个数字相除",
                "inputSchema": INPUT_SCHEMA,
                "outputSchema": OUTPUT_SCHEMA,
            }]})

        if method == "tools/call":
            if not has_id:
                return None
            params = message.get("params")
            if not isinstance(params, dict) or not isinstance(params.get("name"), str):
                return rpc_error(request_id, -32602, "Invalid params")
            if params["name"] != "divide":
                return rpc_error(request_id, -32602, "Unknown tool")
            arguments = params.get("arguments")
            if (not isinstance(arguments, dict) or set(arguments) != {"expression"}
                    or not isinstance(arguments.get("expression"), str)
                    or not 1 <= len(arguments["expression"]) <= 80):
                return rpc_error(request_id, -32602, "Invalid arguments")
            try:
                result = calculate(arguments["expression"])
            except (ValueError, ZeroDivisionError, OverflowError) as error:
                return rpc_result(request_id, {
                    "content": [{"type": "text", "text": str(error)}],
                    "isError": True,
                })
            return rpc_result(request_id, {
                "content": [{"type": "text", "text": f"结果：{result:g}"}],
                "structuredContent": {"result": result},
                "isError": False,
            })

        return rpc_error(request_id, -32601, "Method not found") if has_id else None


def encode_message(message: dict[str, Any]) -> bytes:
    return (json.dumps(message, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


def serve(stdin: TextIO, stdout: TextIO) -> None:
    server = LocalMCPServer()
    for line in stdin:
        if not line.strip():
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            response = rpc_error(None, -32700, "Parse error")
        else:
            response = server.handle(message)
        if response is not None:
            stdout.write(json.dumps(response, ensure_ascii=False, separators=(",", ":")) + "\n")
            stdout.flush()


class StdioMCPClient:
    def __init__(self, script: Path) -> None:
        self.process = subprocess.Popen(
            [sys.executable, "-B", str(script), "--serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        self.next_id = 1
        self.server_info: dict[str, Any] = {}

    def _write(self, message: dict[str, Any]) -> None:
        assert self.process.stdin is not None
        self.process.stdin.write(json.dumps(message, ensure_ascii=False, separators=(",", ":")) + "\n")
        self.process.stdin.flush()

    def _read(self) -> dict[str, Any]:
        assert self.process.stdout is not None
        line = self.process.stdout.readline()
        if not line:
            assert self.process.stderr is not None
            raise RuntimeError("Server 提前退出：" + self.process.stderr.read())
        return json.loads(line)

    def notify(self, method: str) -> None:
        self._write({"jsonrpc": "2.0", "method": method})

    def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        request_id = self.next_id
        self.next_id += 1
        message: dict[str, Any] = {"jsonrpc": "2.0", "id": request_id, "method": method}
        if params is not None:
            message["params"] = params
        self._write(message)
        response = self._read()
        if response.get("id") != request_id:
            raise RuntimeError(f"响应 id 不匹配：期望 {request_id}，收到 {response.get('id')}")
        return response

    def connect(self) -> None:
        response = self.request("initialize", {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "book-client", "version": "1.0.0"},
        })
        if "error" in response:
            raise RuntimeError(response["error"])
        result = response["result"]
        if result["protocolVersion"] != PROTOCOL_VERSION:
            raise RuntimeError("协议版本协商失败")
        self.server_info = result
        self.notify("notifications/initialized")

    def close(self) -> None:
        if self.process.stdin is not None:
            self.process.stdin.close()
        self.process.wait(timeout=5)


def demo(script: Path) -> None:
    client = StdioMCPClient(script)
    try:
        client.connect()
        listed = client.request("tools/list")
        called = client.request("tools/call", {"name": "divide", "arguments": {"expression": "3/4"}})
        failed = client.request("tools/call", {"name": "divide", "arguments": {"expression": "1/0"}})
        unknown = client.request("tools/call", {"name": "delete_file", "arguments": {}})
        print("协议版本=" + PROTOCOL_VERSION + "；Server=" + json.dumps(SERVER_INFO, ensure_ascii=False, sort_keys=True))
        print("initialize=" + json.dumps(client.server_info, ensure_ascii=False, sort_keys=True))
        print("tools=" + json.dumps(listed["result"]["tools"], ensure_ascii=False, sort_keys=True))
        print("call=" + json.dumps(called, ensure_ascii=False, sort_keys=True))
        print("tool_error=" + json.dumps(failed, ensure_ascii=False, sort_keys=True))
        print("protocol_error=" + json.dumps(unknown, ensure_ascii=False, sort_keys=True))
        print("说明：真实 stdio 子进程；initialize 后发送无 id 的 initialized 通知；未联网、未安装 SDK。")
    finally:
        client.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--serve", action="store_true", help="作为 stdio Server 运行")
    mode.add_argument("--demo", action="store_true", help="启动本地 Server 并演示握手与调用")
    args = parser.parse_args()
    if args.serve:
        serve(sys.stdin, sys.stdout)
    else:
        demo(Path(__file__).resolve())


if __name__ == "__main__":
    main()
