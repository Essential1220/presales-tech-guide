"""本地 HTTP 教学实验：200、模拟 401，以及 502 后有限重试；不访问真实服务。"""
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import threading

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


@contextmanager
def local_http_server():
    state = {"counts": {}, "statuses": [], "requests": []}

    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(2)

        def log_message(self, format, *args):
            pass  # 由 main 输出教学结果，不输出默认访问日志。

        def do_GET(self):
            counts = state["counts"]
            counts[self.path] = counts.get(self.path, 0) + 1
            state["requests"].append(dict(self.headers))
            status = 200
            if self.path == "/orders/1":
                payload = {"id": 1, "status": "ready", "message": "本地完整响应"}
            elif self.path == "/unauthorized":
                # 只模拟状态码，不要求、接收或回显任何凭据。
                status, payload = 401, {"error": "simulated unauthorized"}
            elif self.path == "/flaky" and counts[self.path] == 1:
                status, payload = 502, {"error": "simulated bad gateway"}
            elif self.path == "/flaky":
                payload = {"status": "recovered"}
            elif self.path == "/bad-json":
                payload = None
            else:
                status, payload = 404, {"error": "not found"}
            body = (b"not JSON" if payload is None else
                    json.dumps(payload, ensure_ascii=False).encode("utf-8"))
            state["statuses"].append(status)
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    # 端口 0 由系统分配；构造完成后已经 bind/listen，客户端不会抢跑。
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever,
                                  kwargs={"poll_interval": 0.05})
        state.update(server=server, thread=thread)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", state
        finally:
            server.shutdown()
            thread.join(timeout=3)
            if thread.is_alive():
                raise RuntimeError("local HTTP server did not stop")


def make_session():
    session = requests.Session()
    # 不读取环境代理或 .netrc，避免本地请求绕到代理或自动携带凭据。
    session.trust_env = False
    retries = Retry(total=2, connect=0, read=0, other=0, status=2,
                    backoff_factor=0.05, status_forcelist=(502, 503, 504),
                    allowed_methods=frozenset({"GET"}),
                    respect_retry_after_header=False, raise_on_status=False)
    session.mount("http://", HTTPAdapter(max_retries=retries))
    return session


def fetch_json(session, url):
    # 连接 1 秒、读 2 秒；这是单次操作超时，不是总耗时上限或熔断器。
    with session.get(url, timeout=(1, 2), allow_redirects=False) as response:
        response.raise_for_status()
        try:
            return response.json()
        except requests.exceptions.JSONDecodeError as error:
            raise ValueError("响应不是有效 JSON") from error


def main():
    with local_http_server() as (url, state), make_session() as session:
        print("200 OK:", fetch_json(session, url + "/orders/1"))
        try:
            fetch_json(session, url + "/unauthorized")
        except requests.HTTPError as error:
            print("模拟 HTTP 错误:", error.response.status_code,
                  "请求次数:", state["counts"]["/unauthorized"], "（不重试）")
        print("502 -> 200:", fetch_json(session, url + "/flaky"),
              "请求次数:", state["counts"]["/flaky"])
    print("仅本地 HTTP 行为演示；不验证真实鉴权、HTTPS/TLS 或生产服务。")


if __name__ == "__main__":
    main()
