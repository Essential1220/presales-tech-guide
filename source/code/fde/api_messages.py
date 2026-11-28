#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare Chat Completions, Responses and Anthropic Messages using stdlib HTTP.

Configuration comes only from OPENAI_API_KEY and OPENAI_BASE_URL.  --dry-run
prints a redacted request and never opens a network connection.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from typing import Any, Callable, Iterator
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

# Official references:
# https://developers.openai.com/api/reference
# https://platform.claude.com/docs/en/api/messages-streaming

for output_stream in (sys.stdout, sys.stderr):
    if hasattr(output_stream, "reconfigure"):
        output_stream.reconfigure(encoding="utf-8")


class ApiError(RuntimeError):
    """A deliberately sanitized error safe to show in a customer demo."""


@dataclass
class PreparedRequest:
    provider: str
    url: str
    headers: dict[str, str]
    payload: dict[str, Any]
    dry_run: bool


def endpoint_url(base: str, path: str) -> str:
    base = base.rstrip("/")
    return base if base.endswith(path) else f"{base}/{path}"


def validate_base_url(base: str) -> None:
    try:
        parsed = urlsplit(base)
        hostname = parsed.hostname
        port = parsed.port
    except ValueError:
        raise ApiError("OPENAI_BASE_URL is not a valid URL") from None
    if parsed.scheme not in {"https", "http"} or not parsed.netloc:
        raise ApiError("OPENAI_BASE_URL must be an absolute HTTP(S) URL")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ApiError("OPENAI_BASE_URL must not contain credentials, query or fragment")
    if parsed.scheme == "http" and parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise ApiError("remote API base URLs must use HTTPS")


def prepare_request(
    provider: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    system: str = "",
    max_tokens: int = 256,
    stream: bool = False,
    tools: list[dict[str, Any]] | None = None,
    dry_run: bool = False,
) -> PreparedRequest:
    if provider not in {"chat", "responses", "anthropic"}:
        raise ApiError("unsupported provider")
    if not model.strip() or max_tokens <= 0:
        raise ApiError("model must be non-empty and max_tokens must be positive")

    default_base = "https://api.anthropic.com/v1" if provider == "anthropic" else "https://api.openai.com/v1"
    base = os.environ.get("OPENAI_BASE_URL", default_base).strip().rstrip("/")
    key = "" if dry_run else os.environ.get("OPENAI_API_KEY", "").strip()
    validate_base_url(base)
    if not dry_run and not key:
        raise ApiError("OPENAI_API_KEY is required unless --dry-run is used")

    if provider == "chat":
        path = "chat/completions"
        payload: dict[str, Any] = {
            "model": model,
            "messages": ([{"role": "system", "content": system}] if system else []) + messages,
            "max_tokens": max_tokens,
            "stream": stream,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    elif provider == "responses":
        path = "responses"
        payload = {
            "model": model,
            "input": messages,
            "instructions": system,
            "max_output_tokens": max_tokens,
            "stream": stream,
        }
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "name": tool["function"]["name"],
                    "description": tool["function"].get("description", ""),
                    "parameters": tool["function"]["parameters"],
                }
                for tool in tools
            ]
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    else:
        path = "messages"
        conversation = [message for message in messages if message.get("role") != "system"]
        payload = {
            "model": model,
            "system": system or "\n".join(str(m.get("content", "")) for m in messages if m.get("role") == "system"),
            "messages": conversation,
            "max_tokens": max_tokens,
            "stream": stream,
        }
        if tools:
            payload["tools"] = [
                {
                    "name": tool["function"]["name"],
                    "description": tool["function"].get("description", ""),
                    "input_schema": tool["function"]["parameters"],
                }
                for tool in tools
            ]
        headers = {
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }

    if dry_run:
        headers = {
            name: "<redacted>" if name.lower() in {"authorization", "x-api-key"} else value
            for name, value in headers.items()
        }
    return PreparedRequest(provider, endpoint_url(base, path), headers, payload, dry_run)


def post_json(request: PreparedRequest, timeout: float) -> dict[str, Any]:
    if request.dry_run:
        raise ApiError("dry-run request cannot be sent")
    body = json.dumps(request.payload, ensure_ascii=False).encode("utf-8")
    http_request = Request(request.url, data=body, headers=request.headers, method="POST")
    try:
        with urlopen(http_request, timeout=timeout) as response:
            raw = response.read()
    except HTTPError as error:
        category = "rate_limit" if error.code == 429 else "http_error"
        raise ApiError(f"upstream HTTP {error.code} ({category})") from None
    except (URLError, TimeoutError, OSError):
        raise ApiError("network error or timeout; check base URL, network and retry budget") from None
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise ApiError("upstream returned invalid JSON") from None
    if not isinstance(parsed, dict):
        raise ApiError("upstream JSON must be an object")
    return parsed


def iter_sse(response: Any) -> Iterator[tuple[str, dict[str, Any]]]:
    event_name = ""
    data_lines: list[str] = []
    for raw_line in response:
        line = raw_line.decode("utf-8").rstrip("\r\n")
        if not line:
            if data_lines:
                data = "\n".join(data_lines)
                if data == "[DONE]":
                    yield "[DONE]", {}
                else:
                    try:
                        parsed = json.loads(data)
                    except json.JSONDecodeError:
                        raise ApiError("stream contained invalid JSON") from None
                    if isinstance(parsed, dict):
                        yield event_name or str(parsed.get("type", "message")), parsed
                event_name, data_lines = "", []
            continue
        if line.startswith(":"):
            continue
        field, _, value = line.partition(":")
        if value.startswith(" "):
            value = value[1:]
        if field == "event":
            event_name = value
        elif field == "data":
            data_lines.append(value)


def stream_text(
    request: PreparedRequest, timeout: float, on_delta: Callable[[str], None]
) -> tuple[str, dict[str, Any] | None]:
    if request.dry_run:
        raise ApiError("dry-run request cannot be streamed")
    body = json.dumps(request.payload, ensure_ascii=False).encode("utf-8")
    headers = {**request.headers, "Accept": "text/event-stream"}
    http_request = Request(request.url, data=body, headers=headers, method="POST")
    chunks: list[str] = []
    usage: dict[str, Any] | None = None
    finished = False
    try:
        with urlopen(http_request, timeout=timeout) as response:
            for event, data in iter_sse(response):
                if event == "error" or data.get("type") == "error":
                    raise ApiError("upstream stream error")
                if request.provider == "anthropic":
                    if event == "message_stop" or data.get("type") == "message_stop":
                        finished = True
                        break
                    delta = data.get("delta", {})
                    text = delta.get("text", "") if data.get("type") == "content_block_delta" else ""
                    if data.get("type") == "message_delta":
                        usage = data.get("usage", usage)
                elif request.provider == "responses":
                    if event in {"response.failed", "response.incomplete"}:
                        status = event.removeprefix("response.")
                        raise ApiError(f"upstream response {status}")
                    if event == "response.output_text.delta":
                        text = data.get("delta", "")
                    elif event == "response.completed":
                        finished = True
                        usage = data.get("response", {}).get("usage")
                        break
                    else:
                        text = ""
                else:
                    if event == "[DONE]":
                        finished = True
                        break
                    choice = (data.get("choices") or [{}])[0]
                    text = (choice.get("delta") or {}).get("content") or ""
                    usage = data.get("usage", usage)
                if text:
                    chunks.append(text)
                    on_delta(text)
    except HTTPError as error:
        raise ApiError(f"upstream HTTP {error.code} while streaming") from None
    except (URLError, TimeoutError, OSError):
        raise ApiError("stream interrupted by network error or timeout") from None
    if not finished:
        raise ApiError("stream ended without a completion event")
    return "".join(chunks), usage


def content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(block.get("text", "")) for block in content if isinstance(block, dict)
        )
    return ""


def extract_text(provider: str, response: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
    try:
        if provider == "chat":
            text = content_text(response["choices"][0]["message"].get("content"))
            usage = response.get("usage")
        elif provider == "responses":
            status = response.get("status")
            if status in {"failed", "incomplete"}:
                raise ApiError(f"upstream response {status}")
            output = response.get("output", [])
            texts: list[str] = []
            for item in output:
                if item.get("type") == "message":
                    texts.append(content_text(item.get("content", [])))
            text = "".join(texts) or content_text(response.get("output_text"))
            usage = response.get("usage")
        else:
            text = "".join(
                str(block.get("text", ""))
                for block in response.get("content", [])
                if block.get("type") == "text"
            )
            usage = response.get("usage")
    except (KeyError, IndexError, TypeError, AttributeError):
        raise ApiError("response schema did not match the selected provider") from None
    return text, usage


def printable_request(request: PreparedRequest) -> dict[str, Any]:
    return {
        "dry_run": request.dry_run,
        "network": "not-used" if request.dry_run else "http-post",
        "method": "POST",
        "url": request.url,
        "headers": request.headers,
        "body": request.payload,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", nargs="?", default="用一句话解释什么是 Agent。")
    parser.add_argument("--provider", choices=["chat", "responses", "anthropic"], default="chat")
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--system", default="你是一位简洁的中文技术助手。")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    messages = [{"role": "user", "content": args.prompt}]
    request = prepare_request(
        args.provider,
        args.model,
        messages,
        system=args.system,
        max_tokens=args.max_tokens,
        stream=args.stream,
        dry_run=args.dry_run,
    )
    if args.dry_run:
        print(json.dumps(printable_request(request), ensure_ascii=False, indent=2))
        return
    if args.stream:
        text, usage = stream_text(request, args.timeout, lambda delta: print(delta, end="", flush=True))
        print()
    else:
        response = post_json(request, args.timeout)
        text, usage = extract_text(args.provider, response)
        print(text)
    print("usage=" + json.dumps(usage, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except ApiError as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1) from None
