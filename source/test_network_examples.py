"""Local-only regression tests; run with python -B -m unittest discover -s source -p test_network_examples.py -v."""
import contextlib
import importlib.util
import io
from pathlib import Path
import socket
import struct
import subprocess
import sys
import time
import unittest
from unittest.mock import patch

import requests


RUN = Path(__file__).resolve().parent / "code" / "_run"


def load_example(filename):
    """Old examples must fail safely, before network I/O or thread creation."""
    spec = importlib.util.spec_from_file_location("network_example", RUN / filename)
    module = importlib.util.module_from_spec(spec)
    output = io.StringIO()
    with contextlib.ExitStack() as stack:
        stack.enter_context(contextlib.redirect_stdout(output))
        stack.enter_context(contextlib.redirect_stderr(output))
        for target in ("requests.sessions.Session.request", "socket.socket",
                       "threading.Thread.start"):
            stack.enter_context(patch(target, side_effect=AssertionError(
                "import must not request, bind, connect, or start threads")))
        spec.loader.exec_module(module)
    if output.getvalue():
        raise AssertionError("import must not print: " + output.getvalue())
    return module


class ImportTests(unittest.TestCase):
    def test_http_import_is_quiet_and_has_no_io(self):
        load_example("12.3_1.py")

    def test_socket_import_is_quiet_and_has_no_io(self):
        load_example("12.4_1.py")


class HTTPTests(unittest.TestCase):
    def setUp(self):
        self.example = load_example("12.3_1.py")

    def test_complete_json_retry_counts_and_no_credentials(self):
        with self.example.local_http_server() as (url, state):
            with self.example.make_session() as session:
                self.assertFalse(session.trust_env)
                self.assertEqual(self.example.fetch_json(session, url + "/orders/1"),
                                 {"id": 1, "status": "ready", "message": "本地完整响应"})
                self.assertEqual(self.example.fetch_json(session, url + "/flaky"),
                                 {"status": "recovered"})
                self.assertEqual(state["counts"], {"/orders/1": 1, "/flaky": 2})
                self.assertEqual(state["statuses"], [200, 502, 200])
                for request in state["requests"]:
                    headers = {key.lower(): value for key, value in request.items()}
                    self.assertNotIn("authorization", headers)
                    self.assertNotIn("cookie", headers)
                    self.assertNotIn("proxy-authorization", headers)
            thread = state["thread"]
        self.assertFalse(thread.is_alive())
        self.assertEqual(state["server"].fileno(), -1)

    def test_401_is_reported_without_retry(self):
        with self.example.local_http_server() as (url, state):
            with self.example.make_session() as session:
                with self.assertRaises(requests.HTTPError) as caught:
                    self.example.fetch_json(session, url + "/unauthorized")
                self.assertEqual(caught.exception.response.status_code, 401)
                self.assertEqual(state["counts"], {"/unauthorized": 1})
                self.assertEqual(state["statuses"], [401])

    def test_invalid_json_has_explicit_error(self):
        with self.example.local_http_server() as (url, _):
            with self.example.make_session() as session:
                with self.assertRaisesRegex(ValueError, "JSON"):
                    self.example.fetch_json(session, url + "/bad-json")


class FragmentedSocket:
    """Force partial reads deterministically, including the four-byte header."""
    def __init__(self, wire):
        self.wire = wire
        self.calls = 0

    def recv(self, size):
        self.calls += 1
        chunk, self.wire = self.wire[:min(size, 2)], self.wire[min(size, 2):]
        return chunk


class SocketTests(unittest.TestCase):
    def setUp(self):
        self.example = load_example("12.4_1.py")

    def test_tcp_partial_reads_preserve_two_frame_boundaries(self):
        first, second = b"first frame" * 500, b"second frame"
        wire = struct.pack("!I", len(first)) + first
        wire += struct.pack("!I", len(second)) + second
        stream = FragmentedSocket(wire)
        self.assertEqual(self.example.recv_frame(stream), first)
        self.assertEqual(self.example.recv_frame(stream), second)
        self.assertGreater(stream.calls, 10)
        self.assertEqual(stream.wire, b"")

    def test_tcp_truncation_is_not_a_complete_response(self):
        for wire in (b"\x00\x00", struct.pack("!I", 6) + b"abc"):
            with self.subTest(wire=wire), self.assertRaises(EOFError):
                self.example.recv_frame(FragmentedSocket(wire))

    def test_tcp_oversized_frame_is_rejected(self):
        stream = FragmentedSocket(struct.pack("!I", self.example.MAX_FRAME + 1))
        with self.assertRaises(ValueError):
            self.example.recv_frame(stream)

    def test_tcp_empty_frame(self):
        self.assertEqual(self.example.recv_frame(FragmentedSocket(b"\0\0\0\0")), b"")

    def test_tcp_full_echo_larger_than_one_recv(self):
        payload = "完整消息".encode("utf-8") * 2000
        self.assertEqual(self.example.tcp_demo(payload), b"TCP-ACK:" + payload)

    def test_udp_local_echo(self):
        self.assertEqual(self.example.udp_demo(b"hello"), b"UDP-ACK:hello")

    def test_udp_timeout_is_bounded_without_port_race(self):
        # Reserve a real UDP socket but deliberately never reply: no ICMP/port reuse race.
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sink:
            sink.bind(("127.0.0.1", 0))
            start = time.monotonic()
            with self.assertRaises(socket.timeout):
                self.example.udp_request(sink.getsockname(), b"hello", timeout=0.1)
            self.assertLess(time.monotonic() - start, 2)

    def test_tcp_read_timeout_is_bounded(self):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen(1)
            listener.settimeout(1)
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as client:
                client.settimeout(0.1)
                client.connect(listener.getsockname())
                connection, _ = listener.accept()
                with connection:
                    start = time.monotonic()
                    with self.assertRaises(socket.timeout):
                        self.example.recv_frame(client)
                    self.assertLess(time.monotonic() - start, 2)


class BoundedCLITests(unittest.TestCase):
    def test_both_clis_exit_without_hanging(self):
        # Guard the import first, so running the regressions on old code stays offline.
        for filename in ("12.3_1.py", "12.4_1.py"):
            with self.subTest(filename=filename):
                load_example(filename)
                result = subprocess.run(
                    [sys.executable, "-B", "-X", "utf8", str(RUN / filename)],
                    capture_output=True, text=True, encoding="utf-8", timeout=10,
                    check=False)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stderr, "")
                if filename == "12.3_1.py":
                    self.assertIn("401", result.stdout)
                    self.assertIn("502", result.stdout)
                    self.assertIn("200", result.stdout)
                else:
                    self.assertIn("TCP-ACK:hello", result.stdout)
                    self.assertIn("UDP-ACK:hello", result.stdout)
                    self.assertIn("timeout", result.stdout.lower())
                self.assertNotIn("Bearer", result.stdout)


if __name__ == "__main__":
    unittest.main()
