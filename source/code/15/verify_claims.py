"""核验第 15 篇正文中的传输、CIDR、首部、窗口和可用性数字。

只使用 Python 标准库，不访问网络。运行：
    python -B source/code/15/verify_claims.py
"""
from __future__ import annotations

from fractions import Fraction
import ipaddress
import math
import random
import struct


# 来自本篇引用的协议规范；端口是传统默认值，实际部署可以修改。
DEFAULT_PORTS = {
    "HTTP": ("TCP", 80),
    "HTTPS": ("TCP", 443),
    "DNS": ("UDP/TCP", 53),
    "DHCP": ("UDP", (67, 68)),
    "FTP": ("TCP", (21, 20)),
    "SMTP": ("TCP", (25, 587)),
    "POP3": ("TCP", 110),
    "IMAP4": ("TCP", 143),
    "Telnet": ("TCP", 23),
    "SSH": ("TCP", 22),
}
HEADER_LIMITS = {"IPv4": (20, 60), "IPv6": (40, 40), "TCP": (20, 60), "UDP": (8, 8)}
ROUTING_PORTS = {"RIP": ("UDP", 520), "OSPF": ("IP", 89), "BGP": ("TCP", 179)}
RIP_MAX_HOPS = 15
RIP_UNREACHABLE = 16
IPV6_MIN_LINK_MTU = 1280
BACKUP_321 = (3, 2, 1)
SPECIAL_IPV4_NETWORKS = {
    "this-host": "0.0.0.0/32",
    "default-route": "0.0.0.0/0",
    "limited-broadcast": "255.255.255.255/32",
    "loopback": "127.0.0.0/8",
    "private-10": "10.0.0.0/8",
    "private-172": "172.16.0.0/12",
    "private-192": "192.168.0.0/16",
    "link-local": "169.254.0.0/16",
    "cgnat": "100.64.0.0/10",
    "multicast": "224.0.0.0/4",
}
SPECIAL_IPV6_NETWORKS = {
    "unspecified": "::/128",
    "loopback": "::1/128",
    "link-local": "fe80::/10",
    "unique-local": "fc00::/7",
    "multicast": "ff00::/8",
}


def _number(value, name, *, allow_zero=True):
    value = float(value)
    if not math.isfinite(value) or value < 0 or (not allow_zero and value == 0):
        raise ValueError(f"{name} 必须是有限的{'非负' if allow_zero else '正'}数")
    return value


def transfer_seconds(size_bytes, bandwidth_bps):
    """理想串行传输下限：字节数 × 8 / 比特每秒。"""
    size_bytes = _number(size_bytes, "size_bytes")
    bandwidth_bps = _number(bandwidth_bps, "bandwidth_bps", allow_zero=False)
    return size_bytes * 8 / bandwidth_bps


def propagation_delay_ms(distance_km, speed_km_s=200_000):
    """传播时延：距离 / 信号速度。默认 200,000 km/s 是教学假设。"""
    distance_km = _number(distance_km, "distance_km")
    speed_km_s = _number(speed_km_s, "speed_km_s", allow_zero=False)
    return distance_km / speed_km_s * 1000


def utilization(actual_bps, capacity_bps):
    actual_bps = _number(actual_bps, "actual_bps")
    capacity_bps = _number(capacity_bps, "capacity_bps", allow_zero=False)
    return actual_bps / capacity_bps


def network_share_percent(part_ms, total_ms):
    part_ms = _number(part_ms, "part_ms")
    total_ms = _number(total_ms, "total_ms", allow_zero=False)
    return part_ms / total_ms * 100


def ring_allreduce_bytes_per_rank(gradient_bytes, ranks):
    """Ring all-reduce 每卡发送量：2 × (N-1)/N × 梯度大小。"""
    if isinstance(gradient_bytes, bool):
        raise ValueError("gradient_bytes 必须是非负数")
    try:
        gradient = Fraction(str(gradient_bytes))
    except (ValueError, ZeroDivisionError) as error:
        raise ValueError("gradient_bytes 必须是非负数") from error
    if gradient < 0:
        raise ValueError("gradient_bytes 必须是非负数")
    if isinstance(ranks, bool) or not isinstance(ranks, int) or ranks < 2:
        raise ValueError("ranks 必须是大于等于 2 的整数")
    return Fraction(2 * (ranks - 1), ranks) * gradient


def internet_checksum(data):
    """RFC 791 首部校验和；奇数长度补一个零字节，校验和字段按 0 处理。"""
    if len(data) % 2:
        data += b"\x00"
    total = sum(struct.unpack(f"!{len(data) // 2}H", data))
    while total >> 16:
        total = (total & 0xFFFF) + (total >> 16)
    return (~total) & 0xFFFF


def parse_ipv4_header(data):
    if len(data) < 20:
        raise ValueError("IPv4 首部不足 20 字节")
    version_ihl, _tos, total_length, identification, flags_offset = struct.unpack(
        "!BBHHH", data[:8]
    )
    version = version_ihl >> 4
    ihl = version_ihl & 0x0F
    header_length = ihl * 4
    if version != 4 or not 5 <= ihl <= 15:
        raise ValueError("不是有效的 IPv4 首部")
    if header_length > len(data) or total_length < header_length or total_length > len(data):
        raise ValueError("IPv4 首部长度或总长度不一致")
    ttl, protocol, checksum, source, destination = struct.unpack("!BBH4s4s", data[8:20])
    return {
        "version": version,
        "header_length": header_length,
        "total_length": total_length,
        "identification": identification,
        "flags": flags_offset >> 13,
        "fragment_offset": (flags_offset & 0x1FFF) * 8,
        "ttl": ttl,
        "protocol": protocol,
        "checksum": checksum,
        "source": str(ipaddress.IPv4Address(source)),
        "destination": str(ipaddress.IPv4Address(destination)),
    }


def parse_ipv6_header(data):
    if len(data) < 40:
        raise ValueError("IPv6 首部不足 40 字节")
    version_tc_flow, payload_length, next_header, hop_limit = struct.unpack(
        "!IHBB", data[:8]
    )
    version = version_tc_flow >> 28
    if version != 6:
        raise ValueError("不是有效的 IPv6 首部")
    if payload_length + 40 > len(data):
        raise ValueError("IPv6 载荷长度超过输入")
    return {
        "version": version,
        "header_length": 40,
        "payload_length": payload_length,
        "next_header": next_header,
        "hop_limit": hop_limit,
        "source": str(ipaddress.IPv6Address(data[8:24])),
        "destination": str(ipaddress.IPv6Address(data[24:40])),
    }


def parse_tcp_header(data):
    if len(data) < 20:
        raise ValueError("TCP 首部不足 20 字节")
    source_port, destination_port, sequence, acknowledgment = struct.unpack(
        "!HHII", data[:12]
    )
    data_offset = data[12] >> 4
    header_length = data_offset * 4
    if not 5 <= data_offset <= 15 or header_length > len(data):
        raise ValueError("TCP 数据偏移无效")
    flag_byte = data[13]
    window, checksum, urgent = struct.unpack("!HHH", data[14:20])
    names = ("FIN", "SYN", "RST", "PSH", "ACK", "URG", "ECE", "CWR")
    return {
        "source_port": source_port,
        "destination_port": destination_port,
        "sequence": sequence,
        "acknowledgment": acknowledgment,
        "header_length": header_length,
        "flags": {name for bit, name in enumerate(names) if flag_byte & (1 << bit)},
        "window": window,
        "checksum": checksum,
        "urgent_pointer": urgent,
    }


def parse_udp_header(data):
    if len(data) < 8:
        raise ValueError("UDP 首部不足 8 字节")
    source_port, destination_port, length, checksum = struct.unpack("!HHHH", data[:8])
    if length < 8 or length > len(data):
        raise ValueError("UDP 长度字段无效")
    return {
        "source_port": source_port,
        "destination_port": destination_port,
        "length": length,
        "checksum": checksum,
    }


def subnet_info(cidr, *, point_to_point=False):
    """IPv4 CIDR 主机范围；/31 仅显式声明点对点时两个地址都可用。"""
    network = ipaddress.ip_network(cidr, strict=False)
    if network.version != 4:
        raise ValueError("本函数只处理 IPv4")
    if point_to_point and network.prefixlen != 31:
        raise ValueError("点对点例外只适用于 /31")
    total = network.num_addresses
    if network.prefixlen == 32:
        first = last = network.network_address
        broadcast = None
        usable = 1
    elif network.prefixlen == 31 and point_to_point:
        first, last, broadcast = network.network_address, network.broadcast_address, network.broadcast_address
        usable = 2
    else:
        first = network.network_address + 1 if total > 2 else None
        last = network.broadcast_address - 1 if total > 2 else None
        broadcast = network.broadcast_address
        usable = max(0, total - 2)
    return {
        "network": network,
        "network_address": network.network_address,
        "broadcast_address": broadcast,
        "first_host": first,
        "last_host": last,
        "total_addresses": total,
        "usable_hosts": usable,
        "netmask": network.netmask,
        "prefixlen": network.prefixlen,
    }


def collapse_prefixes(prefixes):
    """只做精确聚合；不会把额外地址悄悄并入结果。"""
    networks = [ipaddress.ip_network(prefix, strict=False) for prefix in prefixes]
    return [str(network) for network in ipaddress.collapse_addresses(networks)]


def longest_prefix_match(routes, address):
    """routes: (CIDR, next_hop, metric)；同前缀取度量较小者。"""
    destination = ipaddress.ip_address(address)
    matches = []
    for order, (prefix, next_hop, metric) in enumerate(routes):
        network = ipaddress.ip_network(prefix, strict=False)
        if destination in network:
            matches.append((network.prefixlen, -metric, -order, next_hop))
    if not matches:
        return None
    return max(matches)[3]


def weighted_round_robin(weights, request_count):
    """平滑加权轮询；weights 是有序字典或名称到整数权重的映射。"""
    items = list(weights.items())
    if not items or any(isinstance(weight, bool) or not isinstance(weight, int) or weight < 0
                        for _, weight in items):
        raise ValueError("权重必须是非负整数")
    total = sum(weight for _, weight in items)
    if total == 0 or isinstance(request_count, bool) or not isinstance(request_count, int) or request_count < 0:
        raise ValueError("总权重和请求数必须有效")
    current = {name: 0 for name, _ in items}
    result = []
    for _ in range(request_count):
        for name, weight in items:
            current[name] += weight
        selected = max(items, key=lambda item: current[item[0]])[0]
        current[selected] -= total
        result.append(selected)
    return result


def next_expected_ack(segment_starts, segment_size=100, total_bytes=300):
    """累计确认：只跨过已经连续收到的字节，不跳过中间空洞。"""
    if segment_size <= 0 or total_bytes < 0:
        raise ValueError("段大小和总长度必须有效")
    received = set(segment_starts)
    if any(isinstance(start, bool) or not isinstance(start, int) or start < 0 or start % segment_size
           for start in received):
        raise ValueError("段起点必须是对齐的非负整数")
    expected = 0
    while expected < total_bytes and expected in received:
        expected += segment_size
    return min(expected, total_bytes)


def tcp_window_segments(receive_window, congestion_window, mss):
    """实际可发送段数受 rwnd/cwnd 较小者约束。"""
    values = (_number(receive_window, "rwnd"), _number(congestion_window, "cwnd"),
              _number(mss, "mss", allow_zero=False))
    return int(min(values[:2]) // values[2])


def latency_budget(parts_ms):
    """把明确假定为串行的阶段耗时相加。"""
    return sum(_number(part, "阶段耗时") for part in parts_ms)


def availability_downtime_minutes(availability, period_minutes=43_200):
    availability = _number(availability, "availability")
    if availability > 1:
        raise ValueError("availability 必须使用 0～1 的比例")
    period_minutes = _number(period_minutes, "period_minutes", allow_zero=False)
    return period_minutes * (1 - availability)


def classful_ipv4(first_octet):
    if isinstance(first_octet, bool) or not isinstance(first_octet, int) or not 0 <= first_octet <= 255:
        raise ValueError("首字节必须是 0～255 的整数")
    if first_octet < 128:
        return "A", 8
    if first_octet < 192:
        return "B", 16
    if first_octet < 224:
        return "C", 24
    if first_octet < 240:
        return "D", None
    return "E", None


def backoff_delay(attempt, base=0.1, cap=2.0, jitter=0.0):
    """capped exponential backoff；jitter=0 无抖动，jitter=1 为 full jitter。"""
    if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt < 1:
        raise ValueError("attempt 必须从 1 开始")
    base = _number(base, "base", allow_zero=False)
    cap = _number(cap, "cap", allow_zero=False)
    jitter = _number(jitter, "jitter")
    if jitter > 1:
        raise ValueError("jitter 必须在 0～1 之间")
    exponent = min(attempt - 1, 1023)
    envelope = min(cap, base * (2 ** exponent))
    return envelope * (1 - jitter + jitter * random.random())


def _close(actual, expected, tolerance=1e-9):
    if not math.isclose(actual, expected, rel_tol=tolerance, abs_tol=tolerance):
        raise AssertionError(f"{actual!r} != {expected!r}")


def main():
    # 正文关键数字自检；任何公式回归都会让脚本非零退出。
    _close(transfer_seconds(14_000_000_000, 100_000_000), 1120)
    _close(transfer_seconds(14_000_000_000, 1_000_000_000), 112)
    _close(transfer_seconds(14_000_000_000, 10_000_000_000), 11.2)
    _close(transfer_seconds(140_000_000_000, 100_000_000), 11_200)
    _close(network_share_percent(40, 2000), 2.0)
    _close(ring_allreduce_bytes_per_rank(14_000_000_000, 8), Fraction(24_500_000_000))
    _close(transfer_seconds(24_500_000_000, 100_000_000_000), 1.96)
    _close(transfer_seconds(24_500_000_000, 400_000_000_000), 0.49)
    _close(transfer_seconds(28_000_000_000, 100_000_000_000), 2.24)
    _close(transfer_seconds(28_000_000_000, 400_000_000_000), 0.56)
    _close(tcp_window_segments(65_536, 20 * 1460, 1460), 20)
    _close(latency_budget([10, 30, 30, 20, 50, 600]), 740)
    _close(availability_downtime_minutes(0.999), 43.2)
    _close(availability_downtime_minutes(0.9999), 4.32)

    print("模型权重（十进制 GB，FP16=2 字节/参数）")
    print("  7B:", 7_000_000_000 * 2 / 1_000_000_000, "GB")
    print("  70B:", 70_000_000_000 * 2 / 1_000_000_000, "GB")
    print("理想下载下限（未计协议、磁盘、校验和共享带宽）")
    for bandwidth in (100_000_000, 1_000_000_000, 10_000_000_000):
        values = [transfer_seconds(size, bandwidth) for size in (14_000_000_000, 140_000_000_000)]
        print(f"  {bandwidth / 1_000_000:g} Mbps: 14 GB={values[0]:.2f}s, 140 GB={values[1]:.2f}s")
    print("Ring all-reduce 每卡发送量（FP16 梯度 14 GB）")
    for ranks in (2, 8, 16):
        value = ring_allreduce_bytes_per_rank(14_000_000_000, ranks)
        print(f"  N={ranks}: {float(value) / 1_000_000_000:g} GB")
    print("N=8 每卡 24.5 GB：100 Gb/s=", transfer_seconds(24_500_000_000, 100_000_000_000),
          "s；400 Gb/s=", transfer_seconds(24_500_000_000, 400_000_000_000), "s")
    print("N 很大时每卡近 28 GB：100 Gb/s=", transfer_seconds(28_000_000_000, 100_000_000_000),
          "s；400 Gb/s=", transfer_seconds(28_000_000_000, 400_000_000_000), "s")
    print("40 ms / 2000 ms =", network_share_percent(40, 2000), "%")
    print("1000 km / 200000 km/s =", propagation_delay_ms(1000), "ms（教学假设）")

    info = subnet_info("192.168.10.77/26")
    print("常见 IPv4 子网（传统可用主机数）:")
    for prefix in (24, 25, 26, 30, 31, 32):
        prefix_info = subnet_info(f"192.0.2.0/{prefix}", point_to_point=(prefix == 31))
        print(f"  /{prefix}: 总地址={prefix_info['total_addresses']}, 可用={prefix_info['usable_hosts']}")
    print("CIDR 192.168.10.77/26")
    print("  网络:", info["network"], "掩码:", info["netmask"],
          "广播:", info["broadcast_address"], "可用:", info["usable_hosts"])
    print("  首个主机:", info["first_host"], "末个主机:", info["last_host"])
    print("精确聚合:", collapse_prefixes(["192.168.1.0/25", "192.168.1.128/25"]))
    print("不精确相邻示例仍保留两条:",
          collapse_prefixes(["192.168.1.128/25", "192.168.2.0/25"]))
    print("IPv6 规范写法:", ipaddress.IPv6Address("2001:0db8:0000:0000:0000:8a2e:0370:7334"))
    print("特殊 IPv4 网段:", SPECIAL_IPV4_NETWORKS)
    print("特殊 IPv6 网段:", SPECIAL_IPV6_NETWORKS)
    print("最长前缀匹配:",
          longest_prefix_match([("0.0.0.0/0", "默认", 0),
                                ("192.168.0.0/16", "汇总", 0),
                                ("192.168.10.64/26", "具体", 10)], "192.168.10.77"))

    print("首部:", HEADER_LIMITS)
    print("传统默认端口:", DEFAULT_PORTS)
    print("路由协议:", ROUTING_PORTS, "RIP 最大跳数:", RIP_MAX_HOPS,
          "不可达度量:", RIP_UNREACHABLE, "IPv6 最小链路 MTU:", IPV6_MIN_LINK_MTU)
    print("备份 3-2-1:", BACKUP_321)
    print("IPv4 普通最大 UDP 载荷:", 65_535 - 20 - 8, "字节")
    print("累计 ACK：[0,200] ->", next_expected_ack([0, 200]),
          "；[0,100,200] ->", next_expected_ack([0, 100, 200]))
    print("rwnd=65536, cwnd=20×1460, MSS=1460 ->", tcp_window_segments(65_536, 20 * 1460, 1460), "段")

    sequence = weighted_round_robin({"A": 3, "B": 1}, 8)
    print("3:1 平滑加权轮询 8 次:", sequence, "A=", sequence.count("A"), "B=", sequence.count("B"))
    print("串行延迟预算: 首 token=740 ms；再输出 20 token×25 ms=500 ms；末 token=1240 ms")
    print("30 天=43200 分钟：99.9%  downtime=", availability_downtime_minutes(0.999),
          "分钟；99.99%=", availability_downtime_minutes(0.9999), "分钟")
    print("退避包络（jitter=1）:", [round(backoff_delay(i, jitter=1), 3) for i in range(1, 6)])
    print("全部数值自检通过。")


if __name__ == "__main__":
    main()
