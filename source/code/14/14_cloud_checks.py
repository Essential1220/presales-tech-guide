"""第 14 篇统一核验脚本：只使用标准库，不访问网络或真实云资源。

所有价格、容量、可用性和恢复时间都是正文明确标注的教学假设。
函数把假设与计算分开，便于 test_part14.py 检验机制和边界。
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal, getcontext
from ipaddress import ip_network
from typing import Iterable

getcontext().prec = 28
D = Decimal


def subnet_info(cidr: str) -> dict[str, object]:
    """计算严格 IPv4 网段的网络地址、广播地址和常规可用主机数。"""
    network = ip_network(cidr, strict=True)
    if network.version != 4:
        raise ValueError("本教学函数只处理 IPv4")
    if network.prefixlen == 32:
        usable = 1
    elif network.prefixlen == 31:
        usable = 2  # RFC 3021 点对点用法；不是普通局域网容量。
    else:
        usable = network.num_addresses - 2
    return {
        "network": str(network.network_address),
        "broadcast": str(network.broadcast_address),
        "usable_hosts": usable,
        "prefixlen": network.prefixlen,
    }


def networks_overlap(left: str, right: str) -> bool:
    return ip_network(left, strict=False).overlaps(ip_network(right, strict=False))


def can_peer(left: str, right: str) -> bool:
    """只核验网段冲突；真实创建还要双方路由、安全规则和配额。"""
    return not networks_overlap(left, right)


def reachable(graph: dict[str, set[str]], source: str, target: str) -> bool:
    """对等连接只提供直连路径；B 不替 A 向 C 转发。

     transit hub 等传递网络需要显式的中转路由模型，不能套用本函数。
    """
    return source == target or target in graph.get(source, set())


ACL_DOCS = {
    "d1": {"title": "报销制度", "tags": ["报销", "流程", "OA"], "acl": {"all"}},
    "d2": {"title": "部门预算", "tags": ["预算", "市场部"], "acl": {"财务", "市场部"}},
    "d3": {"title": "裁员名单", "tags": ["裁员", "名单"], "acl": {"HR", "高管"}},
}


def acl_retrieve(question: str, user_groups: set[str], top_k: int = 1,
                 mode: str = "pre") -> list[tuple[str, str]]:
    """复现篇外 c141_acl.py 的教学例子：先过滤或先排序再裁剪。"""
    if top_k < 1 or mode not in {"pre", "post"}:
        raise ValueError("top_k 或权限过滤模式无效")

    def allowed(document):
        return "all" in document["acl"] or bool(user_groups & document["acl"])

    candidates = [(key, doc) for key, doc in ACL_DOCS.items()
                  if mode == "post" or allowed(doc)]
    ranked = sorted(candidates,
                    key=lambda item: -sum(tag in question for tag in item[1]["tags"]))[:top_k]
    if mode == "post":
        ranked = [(key, doc) for key, doc in ranked if allowed(doc)]
    return [(key, doc["title"]) for key, doc in ranked]


def replicated_capacity(data_tib: str, copies: int) -> D:
    if copies < 1:
        raise ValueError("副本数至少为 1")
    return D(data_tib) * copies


def raid_capacity(level: str, disks: int = 4, disk_tib: str = "1") -> D:
    """等尺寸磁盘标称容量；RAID 1 表示所有盘保存同一份镜像。"""
    if disks < 2:
        raise ValueError("本表至少需要两块盘")
    level = level.upper()
    if level == "0":
        multiplier = disks
    elif level == "1":
        multiplier = 1
    elif level in {"5", "6"}:
        parity = 1 if level == "5" else 2
        if disks <= parity:
            raise ValueError("磁盘数必须大于校验盘数")
        multiplier = disks - parity
    elif level == "10":
        if disks < 4 or disks % 2:
            raise ValueError("RAID 10 教学例要求至少四块且成对的磁盘")
        multiplier = disks // 2
    else:
        raise ValueError("不支持的 RAID 级别")
    return D(disk_tib) * multiplier


def raid10_survives(failed: Iterable[int], pairs: int = 2) -> bool:
    """RAID 10 只有在每个镜像对至少剩一盘时存活。"""
    failed_per_pair = [0] * pairs
    for disk in failed:
        if disk < 0 or disk >= pairs * 2:
            raise ValueError("磁盘编号超出镜像对范围")
        failed_per_pair[disk // 2] += 1
    return all(count <= 1 for count in failed_per_pair)


def pue(total_kwh: str, it_kwh: str) -> D:
    total, it = D(total_kwh), D(it_kwh)
    if total < it or it <= 0:
        raise ValueError("总能耗必须不小于且 IT 能耗必须大于零")
    return total / it


def downtime_minutes(availability_percent: str, period_hours: int = 720) -> D:
    availability = D(availability_percent)
    if not 0 <= availability <= 100 or period_hours <= 0:
        raise ValueError("可用性或统计周期无效")
    return (D(1) - availability / D(100)) * D(period_hours) * D(60)


def series_availability(parts: Iterable[str]) -> D:
    result = D(1)
    for part in parts:
        value = D(part)
        if not 0 <= value <= 1:
            raise ValueError("可用性必须是 0 到 1 的比例")
        result *= value
    return result


def parallel_availability(left: str, right: str) -> D:
    a, b = D(left), D(right)
    if not (0 <= a <= 1 and 0 <= b <= 1):
        raise ValueError("可用性必须是 0 到 1 的比例")
    return D(1) - (D(1) - a) * (D(1) - b)


def billing_example() -> dict[str, D]:
    hourly, monthly, hours_30, hours_5 = D("0.42"), D("200"), D(720), D(120)
    return {
        "hourly": hourly,
        "monthly": monthly,
        "cost_30_days": hourly * hours_30,
        "cost_5_days": hourly * hours_5,
        "break_even_hours": monthly / hourly,
        "break_even_days": monthly / hourly / D(24),
    }


def recovery_metrics(last_backup: datetime, incident: datetime, restored: datetime) -> dict[str, D]:
    if not last_backup <= incident <= restored:
        raise ValueError("时间必须满足 备份 <= 故障 <= 恢复")
    return {
        "actual_rpo_hours": D(str((incident - last_backup).total_seconds())) / D(3600),
        "actual_rto_hours": D(str((restored - incident).total_seconds())) / D(3600),
    }


def meets_recovery_targets(actual_rpo_hours: D, actual_rto_hours: D,
                           target_rpo_hours: D, target_rto_hours: D) -> bool:
    return actual_rpo_hours <= target_rpo_hours and actual_rto_hours <= target_rto_hours


def pooled_peak(profile_a: Iterable[int], profile_b: Iterable[int]) -> dict[str, int | D]:
    a, b = tuple(profile_a), tuple(profile_b)
    if not a or len(a) != len(b):
        raise ValueError("两组负载曲线必须非空且等长")
    if any(value < 0 for value in a + b):
        raise ValueError("负载不能为负数")
    dedicated = max(a) + max(b)
    pooled = max(x + y for x, y in zip(a, b))
    saving = D(dedicated - pooled)
    return {
        "dedicated_capacity": dedicated,
        "pooled_capacity": pooled,
        "saving": saving,
        "saving_percent": saving / D(dedicated) * D(100) if dedicated else D(0),
    }


class ProbeStateMachine:
    """教学用健康检查状态机：连续失败、重启上限、冷却与复查。"""

    def __init__(self, failure_threshold: int = 2, max_restarts: int = 1,
                 cooldown_seconds: int = 60) -> None:
        if failure_threshold < 1 or max_restarts < 0 or cooldown_seconds < 0:
            raise ValueError("阈值、次数或冷却时间无效")
        self.failure_threshold = failure_threshold
        self.max_restarts = max_restarts
        self.cooldown_seconds = cooldown_seconds
        self.failures = 0
        self.restarts = 0
        self.last_restart_at: int | None = None
        self.awaiting_verification = False
        self.traffic_drained = False

    def observe(self, status_code: int, now: int) -> list[str]:
        if now < 0:
            raise ValueError("虚拟时间不能为负数")
        actions: list[str] = []
        if status_code == 200:
            self.failures = 0
            if self.awaiting_verification:
                actions.append("恢复流量")
                self.awaiting_verification = False
                self.traffic_drained = False
            return actions

        self.failures += 1
        if self.failures < self.failure_threshold:
            return actions
        if self.restarts >= self.max_restarts:
            actions.append("告警并人工介入")
            self.failures = 0
            return actions
        if (self.last_restart_at is not None
                and now - self.last_restart_at < self.cooldown_seconds):
            actions.append("冷却中，不重复重启")
            self.failures = 0
            return actions

        if not self.traffic_drained:
            actions.append("摘除流量")
            self.traffic_drained = True
        actions.append("dry-run 重启")
        actions.append("发送告警")
        self.restarts += 1
        self.last_restart_at = now
        self.failures = 0
        self.awaiting_verification = True
        return actions


TCO_ONPREM_BREAKDOWN = {
    "upfront": {"设备": D(500_000), "机房改造": D(120_000), "实施": D(180_000)},
    "annual": {"电力制冷": D(100_000), "网络": D(36_000), "维保": D(60_000),
               "人力": D(180_000), "许可": D(40_000)},
}
TCO_CLOUD_BREAKDOWN = {
    "upfront": {"迁移": D(100_000), "测试": D(30_000), "培训": D(20_000)},
    "annual": {"计算": D(360_000), "存储": D(80_000), "网络": D(160_000),
               "支持": D(40_000), "安全监控": D(40_000), "人力": D(120_000)},
}
TCO_ONPREM = {
    "upfront": sum(TCO_ONPREM_BREAKDOWN["upfront"].values(), D(0)),
    "annual": sum(TCO_ONPREM_BREAKDOWN["annual"].values(), D(0)),
    "residual": D(80_000),
}
TCO_CLOUD = {
    "upfront": sum(TCO_CLOUD_BREAKDOWN["upfront"].values(), D(0)),
    "annual": sum(TCO_CLOUD_BREAKDOWN["annual"].values(), D(0)),
    "exit": D(40_000),
}


def tco_onprem(years: int = 3, annual: D | None = None) -> D:
    annual_cost = TCO_ONPREM["annual"] if annual is None else D(annual)
    return TCO_ONPREM["upfront"] + annual_cost * years - TCO_ONPREM["residual"]


def tco_cloud(years: int = 3, annual: D | None = None) -> D:
    annual_cost = TCO_CLOUD["annual"] if annual is None else D(annual)
    return TCO_CLOUD["upfront"] + annual_cost * years + TCO_CLOUD["exit"]


def cloud_annual_break_even(years: int = 3) -> D:
    return (tco_onprem(years) - TCO_CLOUD["upfront"] - TCO_CLOUD["exit"]) / years


def report() -> list[str]:
    billing = billing_example()
    recovery = recovery_metrics(datetime(2026, 1, 1, 1),
                                datetime(2026, 1, 1, 10),
                                datetime(2026, 1, 1, 12))
    lines = [
        "第14篇核验：所有价格、容量和故障时间均为教学假设，不是厂商报价或实测。",
        "网段 10.0.1.0/24：可用主机 254；10.0.2.0/24 与 10.0.1.0/24 不重叠。",
        "ACL 示例：普通员工问市场部预算，先过滤返回报销制度，先排序后裁剪返回空。",
        "对等连接：A-B、B-C 可达，A-C 不可达；显式增加 A-C 后才可达。",
        "20 TiB 数据保存 3 副本：60 TiB 原始容量（未计元数据和开销）。",
        "4 块 1 TiB 盘：RAID 0/1/5/6/10 容量依次为 4/1/3/2/2 TiB（RAID 1 为四路镜像）。",
        "RAID 10：坏 1 号盘存活；同时坏 0、1 号盘不存活。",
        "PUE：同周期总能耗 1200 kWh、IT 能耗 800 kWh，PUE=1.50，非 IT 开销=400 kWh。",
        "30 天可用性 99.9%/99.99%/99.999%：允许停机 43.2/4.32/0.432 分钟。",
        "独立组件串联：0.999×0.999=0.998001；并联：1-(1-0.999)^2=0.999999。",
        f"练习计费：30 天={billing['cost_30_days']} 元，5 天={billing['cost_5_days']} 元，"
        f"盈亏平衡={billing['break_even_hours']} 小时={billing['break_even_days']} 天。",
        f"恢复例：实际 RPO={recovery['actual_rpo_hours']} 小时，实际 RTO={recovery['actual_rto_hours']} 小时。",
        "错峰池化：两路各为 60/40 与 40/60，独享峰值容量 120，池化容量 100，节省 20（16.67%）。",
        "三年 TCO：本地 196.80 万元，云 259.00 万元，云多 62.20 万元。",
        f"云年费盈亏平衡={cloud_annual_break_even()} 元；云年费 64/96 万元时 TCO 为 211/307 万元。",
        "VXLAN：租户 IP 包 1500 字节，内层帧 1514 字节；底层 IP 包 1550 字节，外层帧 1564 字节（不计 FCS/VLAN）。",
    ]
    probe = ProbeStateMachine()
    for code, now in ((200, 0), (500, 0), (500, 60), (200, 120)):
        actions = probe.observe(code, now)
        lines.append(f"巡检 t={now} status={code}：{'、'.join(actions) if actions else '无动作'}")
    return lines


if __name__ == "__main__":
    for line in report():
        print(line)
