"""第 15 篇回归测试；只使用标准库和本机回环端口。

运行：PYTHONIOENCODING=utf-8 D:/python/python.exe -B source/test_part15.py -v
"""
from __future__ import annotations

import contextlib
from fractions import Fraction
import importlib.util
import io
import ipaddress
import json
import os
from pathlib import Path
import re
import socket
import struct
import subprocess
import sys
import time
import unittest
from unittest.mock import patch


SOURCE = Path(__file__).resolve().parent
REPO = SOURCE.parent
CODE = SOURCE / "code" / "15"
MD = SOURCE / "md" / "15"
sys.path.insert(0, str(CODE))

import network_examples as net  # noqa: E402
import verify_claims as claims  # noqa: E402


EXPECTED_ANCHORS = {
    "15.1.md": {
        "121-网络基础篇", "主机间的通信方式", "计算机网络的分类", "衡量网络性能的指标",
        "ai-网络落点", "网络协议三要素", "osi-七层与-tcpip-四层速览", "osi-七层模型及作用",
        "为什么要有-tcpip-网络模型", "分层结构有什么好处", "tcpip-模型有哪四层每层有什么协议",
        "各类网络服务为什么要部署在-linux-系统而不是-windows-系统上面", "常见的-linux-命令",
        "售前什么场景要用到-linux", "recap-12.1",
    },
    "15.2.md": {
        "122-通信协议篇", "应用层协议httphttpsdnsftpdhcp", "ai-协议落点", "传输层协议tcpudp",
        "网络层的核心协议ip-及辅助协议", "①-ip-协议", "②-辅助协议", "网络接口层协议ppp",
        "iot-通讯协议mqttcoap", "视频流协议rtsp国标-28181hls", "recap-12.2",
    },
    "15.3.md": {"123-http-篇", "http-协议详解", "http-本地有限重试实验", "recap-12.3"},
    "15.4.md": {
        "124-tcp-篇", "tcp-与-udp-区别", "tcp-三次握手四次挥手",
        "四次挥手中-close-wait-和-time-wait-状态的作用", "tcp-核心机制",
        "代码验证tcp-与-udp-的差别", "recap-12.4",
    },
    "15.5.md": {
        "125-ip-篇", "ip-地址规划公网-ip私网-ip弹性-ip-的区别与应用", "ip-地址的三种编址方式",
        "ip-地址的分类规则", "特殊用途的-ip-地址", "ip-数据报发送流程", "ipv4-与-ipv6-对比",
        "recap-12.5",
    },
    "15.6.md": {
        "126-网络设备与架构篇", "交换机与路由器企业网络基础设备", "路由配置方法", "主流路由协议对比",
        "cdn-内容分发网络提升用户访问速度的技术", "负载均衡高并发系统的流量分发",
        "网络延迟优化策略", "recap-12.6",
    },
    "15.7.md": {
        "127-网络安全篇", "防火墙网络安全第一道防线", "常见网络攻击及应对",
        "vpn-与专线企业安全连接方案", "网络安全防护措施与常见攻击", "网络监控与运维保障业务稳定性",
        "ai-攻击面", "recap-12.7",
    },
}


def load_fresh(filename):
    spec = importlib.util.spec_from_file_location("part15_fresh_" + filename[:-3], CODE / filename)
    module = importlib.util.module_from_spec(spec)
    output = io.StringIO()
    with contextlib.ExitStack() as stack:
        stack.enter_context(contextlib.redirect_stdout(output))
        stack.enter_context(contextlib.redirect_stderr(output))
        for target in ("socket.socket", "threading.Thread.start", "http.client.HTTPConnection"):
            stack.enter_context(patch(target, side_effect=AssertionError("导入不得联网或启动线程")))
        spec.loader.exec_module(module)
    if output.getvalue():
        raise AssertionError("导入不得输出：" + output.getvalue())
    return module


class FragmentedSocket:
    def __init__(self, wire, max_chunk=2):
        self.wire = wire
        self.max_chunk = max_chunk
        self.calls = 0

    def recv(self, size):
        self.calls += 1
        chunk, self.wire = self.wire[:min(size, self.max_chunk)], self.wire[min(size, self.max_chunk):]
        return chunk


class CollectSocket:
    def __init__(self):
        self.sent = []

    def sendall(self, data):
        self.sent.append(data)


def event(kind, payload, event_id):
    return {"event": kind, "data": json.dumps(payload, ensure_ascii=False),
            "id": event_id, "retry": None}


def delta(text, reference, event_id):
    return event("delta", {"text": text, "ref": reference}, event_id)


def done(event_id="4"):
    return event("done", {"count": 3, "refs": ["manual-2.1", "manual-2.2", "manual-2.3"]}, event_id)


class ImportTests(unittest.TestCase):
    def test_import_is_quiet_and_offline(self):
        load_fresh("verify_claims.py")
        load_fresh("network_examples.py")


class CalculationTests(unittest.TestCase):
    def test_download_lower_bounds_and_units(self):
        self.assertAlmostEqual(claims.transfer_seconds(14_000_000_000, 100_000_000), 1120)
        self.assertAlmostEqual(claims.transfer_seconds(14_000_000_000, 1_000_000_000), 112)
        self.assertAlmostEqual(claims.transfer_seconds(14_000_000_000, 10_000_000_000), 11.2)
        self.assertAlmostEqual(claims.transfer_seconds(140_000_000_000, 100_000_000), 11200)
        self.assertAlmostEqual(claims.transfer_seconds(140_000_000_000, 1_000_000_000), 1120)
        self.assertAlmostEqual(claims.transfer_seconds(140_000_000_000, 10_000_000_000), 112)
        self.assertEqual(7_000_000_000 * 2, 14_000_000_000)
        self.assertEqual(70_000_000_000 * 2, 140_000_000_000)
        with self.assertRaises(ValueError):
            claims.transfer_seconds(1, 0)

    def test_delay_utilization_and_network_share(self):
        self.assertEqual(claims.propagation_delay_ms(1000), 5)
        self.assertEqual(claims.utilization(60, 100), 0.6)
        self.assertEqual(claims.network_share_percent(40, 2000), 2)
        self.assertEqual(claims.network_share_percent(50, 2000), 2.5)
        with self.assertRaises(ValueError):
            claims.network_share_percent(1, 0)

    def test_ring_allreduce_formula_and_total(self):
        self.assertEqual(claims.ring_allreduce_bytes_per_rank(14_000_000_000, 8),
                         Fraction(24_500_000_000))
        self.assertEqual(claims.ring_allreduce_bytes_per_rank(14_000_000_000, 2),
                         Fraction(14_000_000_000))
        self.assertEqual(claims.ring_allreduce_bytes_per_rank(14_000_000_000, 16),
                         Fraction(26_250_000_000))
        self.assertAlmostEqual(claims.transfer_seconds(24_500_000_000, 100_000_000_000), 1.96)
        self.assertAlmostEqual(claims.transfer_seconds(24_500_000_000, 400_000_000_000), 0.49)
        self.assertAlmostEqual(claims.transfer_seconds(28_000_000_000, 100_000_000_000), 2.24)
        self.assertAlmostEqual(claims.transfer_seconds(28_000_000_000, 400_000_000_000), 0.56)
        for ranks in (2, 8, 16):
            total = claims.ring_allreduce_bytes_per_rank(14_000_000_000, ranks) * ranks
            self.assertEqual(total, 2 * (ranks - 1) * 14_000_000_000)
        with self.assertRaises(ValueError):
            claims.ring_allreduce_bytes_per_rank(1, 1)

    def test_protocol_constants(self):
        self.assertEqual(claims.HEADER_LIMITS,
                         {"IPv4": (20, 60), "IPv6": (40, 40), "TCP": (20, 60), "UDP": (8, 8)})
        self.assertEqual(claims.DEFAULT_PORTS["HTTP"], ("TCP", 80))
        self.assertEqual(claims.DEFAULT_PORTS["HTTPS"], ("TCP", 443))
        self.assertEqual(claims.DEFAULT_PORTS["DNS"], ("UDP/TCP", 53))
        self.assertEqual(claims.DEFAULT_PORTS["DHCP"], ("UDP", (67, 68)))
        self.assertEqual(claims.DEFAULT_PORTS["FTP"], ("TCP", (21, 20)))
        self.assertEqual(claims.DEFAULT_PORTS["SMTP"], ("TCP", (25, 587)))
        self.assertEqual(claims.ROUTING_PORTS, {"RIP": ("UDP", 520), "OSPF": ("IP", 89), "BGP": ("TCP", 179)})
        self.assertEqual((claims.RIP_MAX_HOPS, claims.RIP_UNREACHABLE), (15, 16))
        self.assertEqual(claims.IPV6_MIN_LINK_MTU, 1280)
        self.assertEqual(claims.BACKUP_321, (3, 2, 1))
        self.assertEqual(claims.SPECIAL_IPV4_NETWORKS["private-10"], "10.0.0.0/8")
        self.assertEqual(claims.SPECIAL_IPV4_NETWORKS["private-172"], "172.16.0.0/12")
        self.assertEqual(claims.SPECIAL_IPV4_NETWORKS["private-192"], "192.168.0.0/16")
        self.assertEqual(claims.SPECIAL_IPV4_NETWORKS["cgnat"], "100.64.0.0/10")
        self.assertEqual(claims.SPECIAL_IPV6_NETWORKS["loopback"], "::1/128")
        self.assertEqual(65_535 - 20 - 8, 65_507)

    def test_ipv4_header_and_checksum(self):
        raw = bytearray(struct.pack("!BBHHHBBH4s4s", 0x45, 0, 20, 1, 0,
                                    64, 6, 0, socket.inet_aton("192.0.2.1"),
                                    socket.inet_aton("198.51.100.2")))
        checksum = claims.internet_checksum(raw)
        struct.pack_into("!H", raw, 10, checksum)
        parsed = claims.parse_ipv4_header(raw)
        self.assertEqual(parsed["header_length"], 20)
        self.assertEqual(parsed["source"], "192.0.2.1")
        self.assertEqual(parsed["destination"], "198.51.100.2")
        self.assertEqual(parsed["protocol"], 6)
        self.assertEqual(claims.internet_checksum(raw), 0)
        with self.assertRaises(ValueError):
            claims.parse_ipv4_header(b"\x45" + b"\x00" * 18)

    def test_ipv6_header(self):
        raw = struct.pack("!IHBB16s16s", 6 << 28, 0, 6, 64,
                          ipaddress.IPv6Address("2001:db8::1").packed,
                          ipaddress.IPv6Address("2001:db8::2").packed)
        parsed = claims.parse_ipv6_header(raw)
        self.assertEqual(parsed["header_length"], 40)
        self.assertEqual(parsed["source"], "2001:db8::1")
        self.assertEqual(parsed["destination"], "2001:db8::2")
        self.assertEqual(parsed["next_header"], 6)
        with self.assertRaises(ValueError):
            claims.parse_ipv6_header(raw[:39])

    def test_tcp_and_udp_headers(self):
        tcp = struct.pack("!HHIIBBHHH", 12345, 443, 100, 0, 5 << 4, 0x02, 65535, 0, 0)
        parsed = claims.parse_tcp_header(tcp)
        self.assertEqual(parsed["header_length"], 20)
        self.assertEqual(parsed["flags"], {"SYN"})
        self.assertEqual(parsed["window"], 65535)
        udp = struct.pack("!HHHH", 12345, 53, 8, 0)
        parsed = claims.parse_udp_header(udp)
        self.assertEqual(parsed["length"], 8)
        with self.assertRaises(ValueError):
            claims.parse_udp_header(b"\x00" * 7)

    def test_cidr_worked_example_and_exceptions(self):
        info = claims.subnet_info("192.168.10.77/26")
        self.assertEqual(str(info["network"]), "192.168.10.64/26")
        self.assertEqual(str(info["netmask"]), "255.255.255.192")
        self.assertEqual(str(info["broadcast_address"]), "192.168.10.127")
        self.assertEqual(str(info["first_host"]), "192.168.10.65")
        self.assertEqual(str(info["last_host"]), "192.168.10.126")
        self.assertEqual(info["usable_hosts"], 62)
        self.assertEqual(claims.subnet_info("192.0.2.0/24")["usable_hosts"], 254)
        self.assertEqual(claims.subnet_info("192.0.2.0/25")["usable_hosts"], 126)
        self.assertEqual(claims.subnet_info("192.0.2.0/30")["usable_hosts"], 2)
        self.assertEqual(str(ipaddress.IPv6Address("2001:0db8:0000:0000:0000:8a2e:0370:7334")),
                         "2001:db8::8a2e:370:7334")
        p2p = claims.subnet_info("192.0.2.0/31", point_to_point=True)
        self.assertEqual(p2p["usable_hosts"], 2)
        self.assertEqual(claims.subnet_info("192.0.2.1/32")["usable_hosts"], 1)
        with self.assertRaises(ValueError):
            claims.subnet_info("2001:db8::/64")
        with self.assertRaises(ValueError):
            claims.subnet_info("192.0.2.0/24", point_to_point=True)

    def test_exact_aggregation_and_longest_prefix(self):
        self.assertEqual(claims.collapse_prefixes(["192.168.1.0/25", "192.168.1.128/25"]),
                         ["192.168.1.0/24"])
        self.assertEqual(claims.collapse_prefixes(["192.168.1.128/25", "192.168.2.0/25"]),
                         ["192.168.1.128/25", "192.168.2.0/25"])
        routes = [("0.0.0.0/0", "default", 0), ("192.168.0.0/16", "summary", 0),
                  ("192.168.10.64/26", "specific", 10)]
        self.assertEqual(claims.longest_prefix_match(routes, "192.168.10.77"), "specific")
        self.assertEqual(claims.longest_prefix_match(routes, "198.51.100.1"), "default")
        self.assertEqual(claims.longest_prefix_match(
            [("192.168.10.64/26", "expensive", 20), ("192.168.10.64/26", "cheap", 5)],
            "192.168.10.77"), "cheap")
        self.assertIsNone(claims.longest_prefix_match([("10.0.0.0/8", "private", 0)], "192.168.1.1"))

    def test_weighted_round_robin_distribution(self):
        sequence = claims.weighted_round_robin({"A": 3, "B": 1}, 8)
        self.assertEqual(sequence, ["A", "A", "B", "A", "A", "A", "B", "A"])
        self.assertEqual((sequence.count("A"), sequence.count("B")), (6, 2))
        with self.assertRaises(ValueError):
            claims.weighted_round_robin({"A": 0}, 3)

    def test_cumulative_ack_and_window(self):
        self.assertEqual(claims.next_expected_ack([0, 200]), 100)
        self.assertEqual(claims.next_expected_ack([0, 100, 200]), 300)
        self.assertEqual(claims.next_expected_ack([200]), 0)
        self.assertEqual(claims.tcp_window_segments(65_536, 20 * 1460, 1460), 20)

    def test_latency_and_availability(self):
        self.assertEqual(claims.latency_budget([10, 30, 30, 20, 50, 600]), 740)
        self.assertEqual(740 + 20 * 25, 1240)
        self.assertAlmostEqual(claims.availability_downtime_minutes(0.999, 43_200), 43.2)
        self.assertAlmostEqual(claims.availability_downtime_minutes(0.9999, 43_200), 4.32)
        with self.assertRaises(ValueError):
            claims.availability_downtime_minutes(99.9)

    def test_classful_ranges_and_backoff_envelope(self):
        self.assertEqual(claims.classful_ipv4(127), ("A", 8))
        self.assertEqual(claims.classful_ipv4(128), ("B", 16))
        self.assertEqual(claims.classful_ipv4(192), ("C", 24))
        self.assertEqual(claims.classful_ipv4(224), ("D", None))
        self.assertEqual(claims.classful_ipv4(240), ("E", None))
        self.assertEqual(claims.backoff_delay(5, jitter=0), 1.6)
        self.assertEqual(claims.backoff_delay(20, jitter=0), 2.0)
        for attempt, envelope in ((1, 0.1), (5, 1.6), (20, 2.0)):
            for _ in range(20):
                delay = claims.backoff_delay(attempt, jitter=1)
                self.assertGreaterEqual(delay, 0)
                self.assertLessEqual(delay, envelope)
        with self.assertRaises(ValueError):
            claims.backoff_delay(1, jitter=1.1)


class SSETests(unittest.TestCase):
    def test_utf8_fragmentation_comments_and_multiline_data(self):
        wire = ": heartbeat\r\nid: 7\r\nevent: delta\r\ndata: 第一行\r\ndata: 第二行\r\nretry: 1500\r\n\r\n".encode()
        events = net.parse_sse(wire)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["event"], "delta")
        self.assertEqual(events[0]["data"], "第一行\n第二行")
        self.assertEqual(events[0]["id"], "7")
        self.assertEqual(events[0]["retry"], 1500)

    def test_crlf_split_and_incomplete_eof(self):
        decoder = net.SSEDecoder()
        self.assertEqual(decoder.feed(b"data: hello\r"), [])
        self.assertEqual(len(decoder.feed(b"\n\r\n")), 1)
        self.assertEqual(net.parse_sse(b"data: unfinished\n"), [])
        self.assertEqual(net.parse_sse(b"event: ping\n\n"), [])

    def test_invalid_retry_and_nul_id_are_ignored(self):
        events = net.parse_sse(b"id: bad\x00id\nretry: soon\ndata: ok\n\n")
        self.assertEqual(events[0]["id"], "")
        self.assertIsNone(events[0]["retry"])

    def test_invalid_utf8_is_rejected(self):
        with self.assertRaises(UnicodeDecodeError):
            net.parse_sse(b"data: \xff\n\n")

    def test_complete_answer_and_duplicate_id(self):
        events = [delta("甲", "manual-2.1", "1"), delta("乙", "manual-2.2", "2"),
                  delta("丙", "manual-2.3", "3"), done()]
        answer = net.collect_answer(events)
        self.assertEqual(answer, {"text": "甲乙丙", "items": 3,
                                  "refs": ["manual-2.1", "manual-2.2", "manual-2.3"]})
        duplicate = [delta("甲", "manual-2.1", "1"), delta("甲", "manual-2.1", "1"),
                     delta("乙", "manual-2.2", "2"), delta("丙", "manual-2.3", "3"), done()]
        self.assertEqual(net.collect_answer(duplicate)["text"], "甲乙丙")

    def test_done_must_be_terminal(self):
        with self.assertRaises(net.StreamContractError):
            net.collect_answer([done(), delta("甲", "manual-2.1", "1"),
                                delta("乙", "manual-2.2", "2"), delta("丙", "manual-2.3", "3")])

    def test_missing_done_is_incomplete(self):
        with self.assertRaises(net.StreamIncomplete):
            net.collect_answer([delta("甲", "manual-2.1", "1")])

    def test_stream_error_is_not_success(self):
        with self.assertRaisesRegex(net.StreamError, "生成失败"):
            net.collect_answer([delta("甲", "manual-2.1", "1"),
                                event("error", {"message": "生成失败"}, "2")])

    def test_wrong_count_refs_and_json_are_rejected(self):
        bad_count = done()
        bad_count["data"] = json.dumps({"count": 2, "refs": ["manual-2.1", "manual-2.2", "manual-2.3"]})
        with self.assertRaises(net.StreamContractError):
            net.collect_answer([delta("甲", "manual-2.1", "1"), delta("乙", "manual-2.2", "2"),
                                delta("丙", "manual-2.3", "3"), bad_count])
        bad_refs = done()
        bad_refs["data"] = json.dumps({"count": 3, "refs": ["manual-2.1", "manual-2.2", "wrong"]})
        with self.assertRaises(net.StreamContractError):
            net.collect_answer([delta("甲", "manual-2.1", "1"), delta("乙", "manual-2.2", "2"),
                                delta("丙", "manual-2.3", "3"), bad_refs])
        with self.assertRaises(net.StreamContractError):
            net.collect_answer([{"event": "delta", "data": "not JSON", "id": "1", "retry": None}])
        with self.assertRaises(net.StreamContractError):
            net.collect_answer([event("unknown", {}, "1")])


class FrameTests(unittest.TestCase):
    def test_partial_reads_preserve_two_frames(self):
        first, second = b"first frame" * 500, b"second frame"
        wire = struct.pack("!I", len(first)) + first + struct.pack("!I", len(second)) + second
        stream = FragmentedSocket(wire)
        self.assertEqual(net.recv_frame(stream), first)
        self.assertEqual(net.recv_frame(stream), second)
        self.assertGreater(stream.calls, 10)
        self.assertEqual(stream.wire, b"")

    def test_truncation_oversize_and_empty_frame(self):
        for wire in (b"\x00\x00", struct.pack("!I", 6) + b"abc"):
            with self.subTest(wire=wire), self.assertRaises(EOFError):
                net.recv_frame(FragmentedSocket(wire))
        with self.assertRaises(ValueError):
            net.recv_frame(FragmentedSocket(struct.pack("!I", net.MAX_FRAME + 1)))
        self.assertEqual(net.recv_frame(FragmentedSocket(b"\0\0\0\0")), b"")

    def test_send_frame_and_real_large_echo(self):
        sink = CollectSocket()
        net.send_frame(sink, b"hello")
        self.assertEqual(sink.sent, [struct.pack("!I", 5) + b"hello"])
        payload = "完整消息".encode("utf-8") * 2000
        self.assertEqual(net.tcp_demo(payload), b"TCP-ACK:" + payload)

    def test_tcp_read_timeout_is_bounded(self):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.bind((net.HOST, 0))
            listener.listen(1)
            listener.settimeout(1)
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as client:
                client.settimeout(0.1)
                client.connect(listener.getsockname())
                connection, _ = listener.accept()
                with connection:
                    start = time.monotonic()
                    with self.assertRaises(socket.timeout):
                        net.recv_frame(client)
                    self.assertLess(time.monotonic() - start, 2)


class HTTPTests(unittest.TestCase):
    def test_success_401_502_bad_json_and_cleanup(self):
        with net.local_http_server() as state:
            address = state["address"]
            self.assertEqual(net.fetch_json_with_retry(address, "/orders/1"),
                             {"id": 1, "status": "ready", "message": "本地完整响应"})
            with self.assertRaises(net.HTTPStatusError) as caught:
                net.fetch_json_with_retry(address, "/unauthorized")
            self.assertEqual(caught.exception.status, 401)
            self.assertEqual(net.fetch_json_with_retry(address, "/flaky", base_delay=0.001,
                                                       cap_delay=0.001, jitter=0),
                             {"status": "recovered"})
            with self.assertRaisesRegex(ValueError, "JSON"):
                net.fetch_json_with_retry(address, "/bad-json")
            self.assertEqual(state["counts"], {"/orders/1": 1, "/unauthorized": 1,
                                               "/flaky": 2, "/bad-json": 1})
            self.assertEqual(state["statuses"], [200, 401, 502, 200, 200])
            for request in state["requests"]:
                for header in ("authorization", "cookie", "proxy-authorization"):
                    self.assertNotIn(header, request["headers"])
            thread = state["thread"]
        self.assertFalse(thread.is_alive())
        self.assertEqual(state["server"].fileno(), -1)

    def test_404_and_zero_retry_budget(self):
        with net.local_http_server() as state:
            with self.assertRaises(net.HTTPStatusError) as caught:
                net.fetch_json_with_retry(state["address"], "/missing")
            self.assertEqual(caught.exception.status, 404)
            self.assertEqual(state["counts"]["/missing"], 1)
            with self.assertRaises(net.HTTPStatusError):
                net.fetch_json_with_retry(state["address"], "/flaky", max_retries=0)
            self.assertEqual(state["counts"]["/flaky"], 1)

    def test_backoff_call_and_total_budget(self):
        waits = []
        with net.local_http_server() as state:
            result = net.fetch_json_with_retry(state["address"], "/flaky", base_delay=0.01,
                                               cap_delay=0.01, jitter=0, sleep=waits.append)
            self.assertEqual(result, {"status": "recovered"})
            self.assertEqual(waits, [0.01])
        waits.clear()
        with net.local_http_server() as state:
            with self.assertRaises(TimeoutError):
                net.fetch_json_with_retry(state["address"], "/flaky", total_timeout=0.5,
                                           base_delay=1, cap_delay=1, jitter=0, sleep=waits.append)
            self.assertEqual(waits, [])
            self.assertLessEqual(state["counts"].get("/flaky", 0), 1)

    def test_transport_errors_are_opt_in(self):
        with patch.object(net, "http_request", side_effect=ConnectionRefusedError("refused")) as call:
            with self.assertRaises(ConnectionRefusedError):
                net.fetch_json_with_retry((net.HOST, 9), "/", max_retries=3, sleep=lambda _: None)
            self.assertEqual(call.call_count, 1)
        with patch.object(net, "http_request", side_effect=[ConnectionRefusedError("refused"),
                                                            (200, {}, b'{"ok":true}')]) as call:
            self.assertEqual(net.fetch_json_with_retry((net.HOST, 9), "/", max_retries=1,
                                                       retry_transport_errors=True, jitter=0,
                                                       sleep=lambda _: None), {"ok": True})
            self.assertEqual(call.call_count, 2)

    def test_loopback_only_and_stream_content_type(self):
        with self.assertRaises(ValueError):
            net.http_request(("127.0.0.2", 80), "/")
        with net.local_http_server() as state:
            with self.assertRaises(ValueError):
                net.read_sse_events(state["address"], "/orders/1")

    def test_real_sse_complete_error_and_truncated(self):
        with net.local_http_server() as state:
            address = state["address"]
            answer = net.collect_answer(net.read_sse_events(address, "/stream"), expected_items=3)
            self.assertEqual(answer["items"], 3)
            self.assertIn("限制三", answer["text"])
            with self.assertRaisesRegex(net.StreamError, "生成失败"):
                net.collect_answer(net.read_sse_events(address, "/stream-error"), expected_items=3)
            with self.assertRaises(net.StreamIncomplete):
                net.collect_answer(net.read_sse_events(address, "/stream-truncated"), expected_items=3)


class UDPTests(unittest.TestCase):
    def test_local_echo_and_bounded_silent_peer(self):
        self.assertEqual(net.udp_demo(b"hello"), b"UDP-ACK:hello")
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sink:
            sink.bind((net.HOST, 0))
            start = time.monotonic()
            with self.assertRaises(socket.timeout):
                net.udp_request(sink.getsockname(), b"hello", timeout=0.1)
            self.assertLess(time.monotonic() - start, 2)

    def test_udp_boundaries(self):
        with self.assertRaises(ValueError):
            net.udp_request(("192.0.2.1", 9), b"hello")
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sink:
            sink.bind((net.HOST, 0))
            with self.assertRaises(ValueError):
                net.udp_request(sink.getsockname(), b"x" * 1025)


class CLITests(unittest.TestCase):
    def test_both_clis_exit_without_hanging(self):
        for filename, markers in (
            ("verify_claims.py", ["全部数值自检通过", "24.5 GB", "62",
                                  "网络: 192.168.10.64/26", "备份 3-2-1"]),
            ("network_examples.py", ["200 OK", "401", "502 -> 200", "SSE 完整回答",
                                     "StreamIncomplete", "TCP-ACK:hello", "UDP-ACK:hello", "timeout"]),
        ):
            with self.subTest(filename=filename):
                env = os.environ.copy()
                env["PYTHONIOENCODING"] = "utf-8"
                result = subprocess.run([sys.executable, "-B", str(CODE / filename)],
                                        capture_output=True, text=True, encoding="utf-8",
                                        timeout=20, check=False, env=env)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stderr, "")
                for marker in markers:
                    self.assertIn(marker, result.stdout)
                self.assertNotIn("Bearer", result.stdout)


class DocumentTests(unittest.TestCase):
    def test_exact_anchor_baseline_and_no_duplicates(self):
        seen = {}
        for filename, expected in EXPECTED_ANCHORS.items():
            text = (MD / filename).read_text(encoding="utf-8")
            anchors = re.findall(r"\{#([^}\s]+)\}", text)
            self.assertEqual(set(anchors), expected, filename)
            self.assertEqual(len(anchors), len(set(anchors)), filename)
            for anchor in anchors:
                self.assertNotIn(anchor, seen, f"重复锚点 {anchor}: {filename} / {seen.get(anchor)}")
                seen[anchor] = filename
        self.assertEqual(len(seen), 61)

    def test_utf8_endings_and_forbidden_question_frames(self):
        for filename in EXPECTED_ANCHORS:
            raw = (MD / filename).read_bytes()
            text = raw.decode("utf-8", errors="strict")
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), filename)
            self.assertNotIn("\ufffd", text, filename)
            self.assertTrue(text.rstrip().endswith("---"), filename)
            self.assertTrue(text.splitlines()[0].startswith("## 15."), filename)
            for phrase in ("合上书答两问", "学完本章自检", "读完可以试着回答", "自测与追问", "谦行"):
                self.assertNotIn(phrase, text, filename)

    def test_links_and_images_resolve(self):
        for filename in EXPECTED_ANCHORS:
            text = (MD / filename).read_text(encoding="utf-8")
            for href in re.findall(r"\]\((source/[^)\s]+)\)", text):
                self.assertTrue((REPO / href.split("#")[0]).is_file(), f"{filename}: {href}")
            for src in re.findall(r'<img\s+src="([^"]+)"', text):
                self.assertTrue((SOURCE / src).is_file(), f"{filename}: {src}")
            self.assertNotIn("source/code/_run/12.3_1.py", text)
            self.assertNotIn("source/code/_run/12.4_1.py", text)

    def test_key_rewrites_and_independent_explanations(self):
        required = {
            "15.1.md": ["排队时延", "处理时延", "传输时延", "传播时延", "24.5 GB", "40 ms", "2%",
                         "source/code/15/verify_claims.py"],
            "15.2.md": ["DHCPDISCOVER", "DHCPOFFER", "DHCPREQUEST", "DHCPACK", "QoS 2", "CON", "NON",
                         "GB/T 28181-2022"],
            "15.3.md": ["请求目标", "Content-Length", "chunked", "幂等", "done", "未完成",
                         "source/code/15/network_examples.py"],
            "15.4.md": ["CLOSE-WAIT", "TIME-WAIT", "累计确认", "65536", "1460", "20 段",
                         "source/code/15/network_examples.py"],
            "15.5.md": ["192.168.10.77/26", "192.168.10.64/26", "62", "最长前缀", "1280",
                         "source/code/15/verify_claims.py"],
            "15.6.md": ["平滑加权", "6 次", "740 ms", "1240 ms",
                         "source/code/15/verify_claims.py"],
            "15.7.md": ["治理", "识别", "保护", "检测", "响应", "恢复", "SSRF", "3-2-1", "提示词注入",
                         "43.2", "99.9%", "source/code/15/verify_claims.py"],
        }
        for filename, markers in required.items():
            text = (MD / filename).read_text(encoding="utf-8")
            for marker in markers:
                self.assertIn(marker, text, f"{filename} 缺少 {marker}")

    def test_unverified_legacy_claims_removed(self):
        all_text = "\n".join((MD / filename).read_text(encoding="utf-8") for filename in EXPECTED_ANCHORS)
        for phrase in ("网络那几十毫秒只占 2%", "7.04", "14 项回归测试", "转化率提升 5%"):
            self.assertNotIn(phrase, all_text)


if __name__ == "__main__":
    unittest.main()
