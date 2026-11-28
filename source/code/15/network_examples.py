"""第 15 篇合并本地实验：HTTP 重试、SSE 完整性、TCP 分帧与 UDP 边界。

只绑定 127.0.0.1 的临时端口，只用标准库，不访问外部服务。
运行：
    python -B source/code/15/network_examples.py
"""
from __future__ import annotations

from contextlib import contextmanager
import codecs
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import socket
import struct
import threading
import time

from verify_claims import backoff_delay


HOST = "127.0.0.1"
IO_TIMEOUT = 2.0
MAX_FRAME = 1024 * 1024


class HTTPStatusError(Exception):
    def __init__(self, status, body):
        super().__init__(f"HTTP {status}")
        self.status = status
        self.body = body


class StreamError(Exception):
    """已经收到流内错误，不能把半段回答标为成功。"""


class StreamIncomplete(StreamError):
    """连接结束但未收到应用约定的成功终止。"""


class StreamContractError(StreamError):
    """事件 JSON、数量或引用不满足应用契约。"""


class SSEDecoder:
    """增量 SSE 解析器：跨字节处理 UTF-8、CR/LF/CRLF 与空行分帧。"""

    def __init__(self):
        self._utf8 = codecs.getincrementaldecoder("utf-8")("strict")
        self._buffer = ""
        self._data = []
        self._event = ""
        self._retry = None
        self.last_event_id = ""

    def _dispatch(self, output):
        if self._data:
            output.append({
                "event": self._event or "message",
                "data": "\n".join(self._data),
                "id": self.last_event_id,
                "retry": self._retry,
            })
        self._data = []
        self._event = ""
        self._retry = None

    def _line(self, line, output):
        if line == "":
            self._dispatch(output)
            return
        if line.startswith(":"):
            return
        field, separator, value = line.partition(":")
        if not separator:
            value = ""
        if value.startswith(" "):
            value = value[1:]
        if field == "data":
            self._data.append(value)
        elif field == "event":
            self._event = value
        elif field == "id":
            if "\x00" not in value:
                self.last_event_id = value
        elif field == "retry":
            if value.isascii() and value.isdigit():
                self._retry = int(value)
        # 未知字段按 SSE 规范忽略。

    def feed(self, chunk, *, final=False):
        if isinstance(chunk, str):
            raise TypeError("SSEDecoder 接收字节，以便验证 UTF-8 分片")
        self._buffer += self._utf8.decode(bytes(chunk), final=final)
        output = []
        while True:
            positions = [pos for pos in (self._buffer.find("\r"), self._buffer.find("\n"))
                         if pos >= 0]
            if not positions:
                break
            pos = min(positions)
            if self._buffer[pos] == "\r" and pos + 1 == len(self._buffer) and not final:
                break  # 等下一字节，区分 CRLF 与单独 CR。
            width = 2 if self._buffer[pos:pos + 2] == "\r\n" else 1
            line = self._buffer[:pos]
            self._buffer = self._buffer[pos + width:]
            self._line(line, output)
        if final:
            # 末尾没有空行的事件仍不完整，不补发成功事件。
            self._buffer = ""
            self._data = []
            self._event = ""
            self._retry = None
        return output


def parse_sse(wire):
    decoder = SSEDecoder()
    events = []
    for byte in wire:
        events.extend(decoder.feed(bytes([byte])))
    events.extend(decoder.feed(b"", final=True))
    return events


def _event_json(event):
    try:
        value = json.loads(event["data"])
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise StreamContractError("事件 data 不是有效 JSON") from error
    if not isinstance(value, dict):
        raise StreamContractError("事件 data 必须是 JSON 对象")
    return value


def collect_answer(events, expected_items=3):
    """应用契约：delta 带 text/ref，done 带 count/refs；按 id 去重。"""
    if isinstance(expected_items, bool) or not isinstance(expected_items, int) or expected_items < 0:
        raise ValueError("expected_items 必须是非负整数")
    pieces, references, done = [], [], None
    seen_ids = set()
    for event in events:
        event_id = event.get("id", "")
        if event_id and event_id in seen_ids:
            continue
        if done is not None:
            raise StreamContractError("done 之后不能出现新的业务事件")
        if event_id:
            seen_ids.add(event_id)
        kind = event.get("event", "message")
        if kind == "error":
            payload = _event_json(event)
            raise StreamError(payload.get("message", "流内错误"))
        if kind == "delta":
            payload = _event_json(event)
            text, reference = payload.get("text"), payload.get("ref")
            if not isinstance(text, str) or not isinstance(reference, str) or not reference:
                raise StreamContractError("delta 缺少字符串 text/ref")
            pieces.append(text)
            references.append(reference)
        elif kind == "done":
            done = _event_json(event)
        else:
            raise StreamContractError(f"未知事件类型：{kind}")
    if done is None:
        raise StreamIncomplete("没有收到 done，回答保持未完成")
    count, done_refs = done.get("count"), done.get("refs")
    if isinstance(count, bool) or not isinstance(count, int):
        raise StreamContractError("done.count 必须是整数")
    if not isinstance(done_refs, list) or any(not isinstance(ref, str) for ref in done_refs):
        raise StreamContractError("done.refs 必须是字符串数组")
    if len(pieces) != expected_items or count != len(pieces):
        raise StreamContractError("内容项数与 done.count 不一致")
    if len(references) != len(set(references)) or len(done_refs) != len(set(done_refs)):
        raise StreamContractError("引用标识不得重复")
    if set(references) != set(done_refs):
        raise StreamContractError("内容引用与 done.refs 不一致")
    return {"text": "".join(pieces), "items": len(pieces), "refs": references}


def recv_exact(connection, size):
    """TCP 是字节流：recv 可能只返回一部分，EOF 也不代表帧完整。"""
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise ValueError("size 必须是非负整数")
    chunks = []
    remaining = size
    while remaining:
        chunk = connection.recv(min(remaining, 4096))
        if not chunk:
            raise EOFError("TCP 帧在收齐前结束")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def recv_frame(connection, max_frame=MAX_FRAME):
    length = struct.unpack("!I", recv_exact(connection, 4))[0]
    if length > max_frame:
        raise ValueError("TCP 帧超过上限")
    return recv_exact(connection, length)


def send_frame(connection, payload, max_frame=MAX_FRAME):
    if len(payload) > max_frame:
        raise ValueError("TCP 帧超过上限")
    connection.sendall(struct.pack("!I", len(payload)) + payload)


@contextmanager
def running_worker(serve):
    """服务器先绑定，再同步启动线程；退出时等待并传播工作线程错误。"""
    ready = threading.Event()
    errors = []

    def worker():
        ready.set()
        try:
            serve()
        except Exception as error:
            errors.append(error)

    thread = threading.Thread(target=worker, name="part15-local-worker")
    thread.start()
    try:
        if not ready.wait(timeout=IO_TIMEOUT):
            raise TimeoutError("本地工作线程未就绪")
        yield
    finally:
        thread.join(timeout=3)
        if thread.is_alive():
            raise RuntimeError("本地工作线程未停止")
    if errors:
        raise RuntimeError("本地工作线程失败") from errors[0]


@contextmanager
def local_http_server():
    """临时回环 HTTP 服务；状态码均为模拟，不实现真实鉴权。"""
    state = {"counts": {}, "statuses": [], "requests": []}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def setup(self):
            super().setup()
            self.connection.settimeout(IO_TIMEOUT)

        def log_message(self, format, *args):
            pass

        def handle(self):
            try:
                super().handle()
            except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError, socket.timeout):
                pass  # 客户端提前关闭或取消是实验要覆盖的失败分支。

        def _record(self, status):
            state["counts"][self.path] = state["counts"].get(self.path, 0) + 1
            state["statuses"].append(status)
            state["requests"].append({
                "method": self.command,
                "path": self.path,
                "headers": {key.lower(): value for key, value in self.headers.items()},
            })

        def _json(self, status, payload):
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._record(status)
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _stream(self, path):
            self._record(200)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            first = ('id: 1\nevent: delta\ndata: {"text":"限制一：需保留购买凭证。",'
                     '"ref":"manual-2.1"}\n\n')
            try:
                if path == "/stream-error":
                    wire = first + 'id: 2\nevent: error\ndata: {"message":"生成失败"}\n\n'
                elif path == "/stream-truncated":
                    wire = first  # 200 已发出，但没有 done，模拟生成中断。
                else:
                    wire = first
                    wire += 'id: 2\nevent: delta\ndata: {"text":"限制二：仅覆盖非人为损坏。","ref":"manual-2.2"}\n\n'
                    wire += 'id: 3\nevent: delta\ndata: {"text":"限制三：须在保修期内申请。","ref":"manual-2.3"}\n\n'
                    wire += 'id: 4\nevent: done\ndata: {"count":3,"refs":["manual-2.1","manual-2.2","manual-2.3"]}\n\n'
                for start in range(0, len(wire), 5):
                    self.wfile.write(wire[start:start + 5].encode("utf-8"))
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass  # 客户端主动取消是正常失败分支。

        def do_GET(self):
            if self.path == "/orders/1":
                self._json(200, {"id": 1, "status": "ready", "message": "本地完整响应"})
            elif self.path == "/unauthorized":
                self._json(401, {"error": "simulated unauthorized"})
            elif self.path == "/flaky":
                count = state["counts"].get(self.path, 0)
                if count == 0:
                    self._json(502, {"error": "simulated bad gateway"})
                else:
                    self._json(200, {"status": "recovered"})
            elif self.path == "/bad-json":
                self._record(200)
                body = b"not JSON"
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path in {"/stream", "/stream-error", "/stream-truncated"}:
                self._stream(self.path)
            else:
                self._json(404, {"error": "not found"})

    # 端口 0 由系统分配；构造完成时已经 bind/listen。
    server = ThreadingHTTPServer((HOST, 0), Handler)
    thread = threading.Thread(target=server.serve_forever,
                              kwargs={"poll_interval": 0.05}, name="part15-http-server")
    state.update(server=server, thread=thread, address=server.server_address)
    thread.start()
    try:
        yield state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)
        if thread.is_alive():
            raise RuntimeError("本地 HTTP 服务未停止")


def _check_address(address):
    if not isinstance(address, tuple) or len(address) != 2 or address[0] != HOST:
        raise ValueError("本地实验只允许 127.0.0.1")
    if isinstance(address[1], bool) or not isinstance(address[1], int) or not 1 <= address[1] <= 65535:
        raise ValueError("端口无效")


def http_request(address, path, *, timeout=IO_TIMEOUT):
    """标准库 HTTP 客户端，不读取环境代理或 .netrc。"""
    _check_address(address)
    connection = http.client.HTTPConnection(HOST, address[1], timeout=timeout)
    try:
        connection.request("GET", path, headers={"Accept": "application/json, text/event-stream"})
        response = connection.getresponse()
        body = response.read()
        headers = {key.lower(): value for key, value in response.getheaders()}
        return response.status, headers, body
    finally:
        connection.close()


def decode_json_response(status, body):
    if not 200 <= status < 300:
        raise HTTPStatusError(status, body)
    try:
        return json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("响应不是有效 JSON") from error


def fetch_json_with_retry(address, path, *, max_retries=1, total_timeout=5.0,
                          per_call_timeout=IO_TIMEOUT, retry_statuses=(502, 503, 504),
                          retry_transport_errors=False, base_delay=0.01, cap_delay=0.1,
                          jitter=1.0, sleep=time.sleep):
    """只对 GET 演示有限重试；默认不重试传输错误，因为结果可能未知。"""
    if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
        raise ValueError("max_retries 必须是非负整数")
    if total_timeout <= 0 or per_call_timeout <= 0:
        raise ValueError("超时必须为正数")
    deadline = time.monotonic() + total_timeout
    for attempt in range(max_retries + 1):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("总重试时限已用尽")
        transport_failed = False
        try:
            status, _headers, body = http_request(
                address, path, timeout=min(per_call_timeout, remaining)
            )
        except (OSError, http.client.HTTPException):
            if not retry_transport_errors or attempt >= max_retries:
                raise
            transport_failed = True
            status = None
            body = b""
        if (transport_failed or status in retry_statuses) and attempt < max_retries:
            delay = backoff_delay(attempt + 1, base=base_delay, cap=cap_delay, jitter=jitter)
            remaining = deadline - time.monotonic()
            if delay > remaining:
                raise TimeoutError("退避等待超过剩余总时限")
            sleep(delay)
            continue
        return decode_json_response(status, body)
    raise AssertionError("不可到达")


def read_sse_events(address, path, *, chunk_size=7, timeout=IO_TIMEOUT):
    _check_address(address)
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size 必须是正整数")
    decoder = SSEDecoder()
    events = []
    connection = http.client.HTTPConnection(HOST, address[1], timeout=timeout)
    try:
        connection.request("GET", path, headers={"Accept": "text/event-stream"})
        response = connection.getresponse()
        if response.status != 200:
            raise HTTPStatusError(response.status, response.read())
        content_type = response.getheader("Content-Type", "").split(";", 1)[0].strip().lower()
        if content_type != "text/event-stream":
            raise ValueError("响应不是 text/event-stream")
        while True:
            chunk = response.read(chunk_size)
            if not chunk:
                break
            events.extend(decoder.feed(chunk))
        events.extend(decoder.feed(b"", final=True))
        return events
    finally:
        connection.close()


def tcp_demo(payload=b"hello"):
    if len(payload) + len(b"TCP-ACK:") > MAX_FRAME:
        raise ValueError("TCP 示例载荷超过上限")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.settimeout(IO_TIMEOUT)
        listener.bind((HOST, 0))
        listener.listen(1)
        address = listener.getsockname()

        def serve():
            connection, _ = listener.accept()
            with connection:
                connection.settimeout(IO_TIMEOUT)
                send_frame(connection, b"TCP-ACK:" + recv_frame(connection))

        with running_worker(serve):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as client:
                client.settimeout(IO_TIMEOUT)
                client.connect(address)
                send_frame(client, payload)
                return recv_frame(client)


def udp_request(address, payload, timeout=IO_TIMEOUT):
    _check_address(address)
    if len(payload) > 1024:
        raise ValueError("UDP 示例载荷不得超过 1024 字节")
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as client:
        client.settimeout(timeout)
        client.sendto(payload, address)
        data, peer = client.recvfrom(65535)
        if peer != address:
            raise ValueError("收到非预期 UDP 对端")
        return data


def udp_demo(payload=b"hello"):
    if len(payload) > 1024:
        raise ValueError("UDP 示例载荷不得超过 1024 字节")
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as server:
        server.settimeout(IO_TIMEOUT)
        server.bind((HOST, 0))
        address = server.getsockname()

        def serve():
            data, peer = server.recvfrom(65535)
            server.sendto(b"UDP-ACK:" + data, peer)

        with running_worker(serve):
            return udp_request(address, payload)


def main():
    with local_http_server() as state:
        address = state["address"]
        print("200 OK:", fetch_json_with_retry(address, "/orders/1"))
        try:
            fetch_json_with_retry(address, "/unauthorized")
        except HTTPStatusError as error:
            print("模拟 401:", error.status, "请求次数:", state["counts"]["/unauthorized"], "（不重试）")
        print("502 -> 200:", fetch_json_with_retry(address, "/flaky", base_delay=0.001,
                                                   cap_delay=0.001),
              "请求次数:", state["counts"]["/flaky"])
        try:
            fetch_json_with_retry(address, "/bad-json")
        except ValueError as error:
            print("坏 JSON:", error)

        answer = collect_answer(read_sse_events(address, "/stream"), expected_items=3)
        print("SSE 完整回答:", answer["items"], "项；", answer["text"])
        try:
            collect_answer(read_sse_events(address, "/stream-error"), expected_items=3)
        except StreamError as error:
            print("SSE 流内错误:", type(error).__name__, error)
        try:
            collect_answer(read_sse_events(address, "/stream-truncated"), expected_items=3)
        except StreamIncomplete as error:
            print("SSE 提前断流:", type(error).__name__, error)
        thread = state["thread"]
    print("HTTP 服务已停止:", not thread.is_alive(), "socket 已关闭:", state["server"].fileno() == -1)

    print("TCP 完整帧:", tcp_demo())
    print("UDP 本地回显:", udp_demo())
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as silent_peer:
        silent_peer.bind((HOST, 0))
        try:
            udp_request(silent_peer.getsockname(), b"hello", timeout=0.1)
        except socket.timeout:
            print("UDP timeout: 绑定端口但不回复，0.1 秒接收超时后退出")
    print("TCP 仍需应用层分帧；UDP 不保证送达或顺序。")
    print("socket 超时限制单次阻塞操作，不是总期限；本例不实现熔断或 UDP 重传。")


if __name__ == "__main__":
    main()
