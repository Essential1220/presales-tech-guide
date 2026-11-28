"""第22篇合并离线示例：纯函数和合成记录，不联网、不执行工具、不写文件。

这些函数说明分母、缓存撤权、精确审批及灰度证据边界；不是生产安全网关、
法律适用判断器或完整验收系统。身份、授权表、版本和审批假定来自可信服务端；
真实系统还需认证、防篡改、并发事务、执行端幂等和持久化审计。
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
import math
from typing import Iterable, Mapping


def _number(value, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("数值必须是有限实数，不能用布尔值代替")
    if not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError("数值越界或非有限")
    return value


def nearest_rank(values: Iterable[float], percentile: float) -> float:
    """最近秩法，不插值；只能合并原始观察，不能平均各实例分位数。"""
    _number(percentile, positive=True)
    if percentile > 1:
        raise ValueError("百分位须处于 (0, 1]")
    ordered = sorted(_number(value) for value in values)
    if not ordered:
        raise ValueError("观察集合不能为空")
    return ordered[math.ceil(percentile * len(ordered)) - 1]


@dataclass(frozen=True)
class Observation:
    case_id: str
    passed: bool | None  # 人工或约定评分产生；None 表示未完成评审。
    completed: bool
    terminal_ms: float  # 含超时的请求终止耗时，不等于成功完整答案时延。
    critical_failure: bool


def poc_report(expected: Mapping[str, str], observations: Iterable[Observation], *,
               min_success: float = .9, max_terminal_p95_ms: float = 3000) -> dict:
    """核对清单完整性并汇总；通过仅针对本函数的教学判据，不证明可上线。"""
    _number(min_success)
    _number(max_terminal_p95_ms, positive=True)
    if min_success > 1 or not expected:
        raise ValueError("阈值越界或题目清单为空")
    if any(not isinstance(key, str) or not key.strip() or not isinstance(label, str)
           or not label.strip() for key, label in expected.items()):
        raise ValueError("题目标识和分层必须是非空字符串")
    rows = list(observations)
    seen = set()
    for row in rows:
        if row.case_id not in expected or row.case_id in seen:
            raise ValueError("存在清单外或重复记录")
        seen.add(row.case_id)
        if row.passed is not None and type(row.passed) is not bool:
            raise ValueError("评分须为布尔值或未评审状态")
        if type(row.completed) is not bool or type(row.critical_failure) is not bool:
            raise ValueError("完成和关键失败状态须显式填写布尔值")
        if not row.completed and row.passed is True:
            raise ValueError("未完成的请求不能记为业务成功")
        _number(row.terminal_ms)
    if seen != set(expected):
        raise ValueError("缺失记录必须补为明确的失败或未知，不能删除分母")
    total = len(expected)
    success = sum(row.passed is True for row in rows)
    unknown = sum(row.passed is None for row in rows)
    critical = sum(row.critical_failure for row in rows)
    p95 = nearest_rank((row.terminal_ms for row in rows), .95)
    if critical or p95 > max_terminal_p95_ms:
        decision = "fail"
    elif unknown:
        decision = "inconclusive"
    else:
        decision = "pass" if success / total >= min_success else "fail"
    by_slice = {}
    for label in sorted(set(expected.values())):
        members = [row for row in rows if expected[row.case_id] == label]
        by_slice[label] = {"total": len(members),
                           "success_rate": sum(row.passed is True for row in members) / len(members),
                           "unknown": sum(row.passed is None for row in members)}
    return {"total": total, "completed": sum(row.completed for row in rows),
            "success_rate": success / total, "unknown": unknown,
            "critical_failures": critical, "p95_terminal_ms": p95,
            "by_slice": by_slice, "decision": decision}


def bid_score(technical: int, quote: int, lowest: int, price_points: int = 30) -> Fraction:
    """只适用于正文教学报价公式，不模拟投标资格或真实评分规则。"""
    _number(technical)
    _number(quote, positive=True)
    _number(lowest, positive=True)
    _number(price_points)
    if quote < lowest:
        raise ValueError("本方有效报价不可能低于所给最低有效报价")
    return (Fraction(str(technical))
            + Fraction(str(price_points)) * Fraction(str(lowest)) / Fraction(str(quote)))


@dataclass(frozen=True)
class CacheEntry:
    tenant: str
    references: tuple[tuple[str, int], ...]
    answer: str


def cached_answer(identity: tuple[str, str], entry: CacheEntry,
                  grants: Mapping[tuple[str, str], set[str]],
                  revisions: Mapping[tuple[str, str], int]) -> str | None:
    """模拟命中后的授权复核；拒绝时不返回答案。不是完整缓存键或历史会话治理。"""
    tenant, user = identity
    if not tenant or not user or tenant != entry.tenant or not entry.references:
        return None
    current = grants.get(identity, set())
    for document, revision in entry.references:
        if (document not in current or type(revision) is not int or revision < 1
                or revisions.get((tenant, document)) != revision):
            return None
    return entry.answer


@dataclass(frozen=True)
class Action:
    tenant: str
    resource: str
    operation: str
    payload_digest: str
    permission_epoch: int


@dataclass(frozen=True)
class Approval:
    identity: tuple[str, str]
    action: Action
    expires_at: float


def make_action(tenant: str, resource: str, operation: str, payload: dict,
                permission_epoch: int) -> Action:
    """服务端规范化参数摘要；摘要本身不证明审批真实性或数据匿名化。"""
    if type(permission_epoch) is not int or permission_epoch < 0:
        raise ValueError("权限版本须为非负整数，不能使用布尔值或浮点数")
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False,
                           separators=(",", ":"), allow_nan=False).encode("utf-8")
    return Action(tenant, resource, operation, hashlib.sha256(canonical).hexdigest(), permission_epoch)


def tool_decision(identity: tuple[str, str], action: Action, *,
                  allowed: set[tuple[str, str]], current_permission_epoch: int,
                  policy_available: bool, now: float, approval: Approval | None = None) -> str:
    """只返回建议的控制决策，没有任何工具执行或审批写入。"""
    if policy_available is not True:
        return "deny_policy_unavailable"
    try:
        _number(now)
    except ValueError:
        return "deny_invalid_clock"
    if not all(identity) or identity[0] != action.tenant:
        return "deny_tenant"
    if action.operation not in {"read", "send"}:
        return "deny_operation"
    if any(type(version) is not int or version < 0
           for version in (action.permission_epoch, current_permission_epoch)):
        return "deny_invalid_permission_version"
    if action.permission_epoch != current_permission_epoch:
        return "deny_permission_version"
    if (action.resource, action.operation) not in allowed:
        return "deny_permission"
    if action.operation == "send":
        if approval is None or approval.identity != identity or approval.action != action:
            return "deny_approval"
        try:
            _number(approval.expires_at)
        except ValueError:
            return "deny_approval"
        if now >= approval.expires_at:
            return "deny_approval"
    return "allow"


def release_decision(*, request_count: int, observed_minutes: float,
                     p95_ms: float | None, error_rate: float | None,
                     critical_incident: bool, acl_current: bool, rollback_ready: bool,
                     min_requests: int = 100, min_minutes: float = 30,
                     max_p95_ms: float = 3000, max_error_rate: float = .01) -> str:
    """教学灰度判据，阈值是设定值；不自动切流，不包含全部质量与覆盖门禁。"""
    if type(min_requests) is not int or min_requests < 1:
        raise ValueError("最少请求数必须是正整数")
    _number(min_minutes, positive=True)
    _number(max_p95_ms, positive=True)
    _number(max_error_rate)
    if max_error_rate > 1:
        raise ValueError("错误率阈值越界")
    if critical_incident is True or acl_current is not True:
        return "stop_and_contain"
    if critical_incident is not False or rollback_ready is not True:
        return "hold"
    if type(request_count) is not int or request_count < 0:
        return "hold"
    try:
        _number(observed_minutes)
        _number(p95_ms)
        _number(error_rate)
    except ValueError:
        return "hold"
    if error_rate > 1:
        return "hold"
    if p95_ms > max_p95_ms or error_rate > max_error_rate:
        return "rollback"
    if request_count < min_requests or observed_minutes < min_minutes:
        return "observe"
    return "expand"


def main() -> None:
    expected = {f"q{i}": "synthetic" for i in range(12)}
    rows = [Observation(f"q{i}", i < 10, i < 11, 5000 if i == 11 else 1000, False)
            for i in range(12)]
    report = poc_report(expected, rows)
    assert report["total"] == 12 and report["decision"] == "fail"
    assert math.isclose(report["success_rate"], 10 / 12)
    assert bid_score(60, 100, 90) == bid_score(57, 90, 90) == 87
    identity = ("tenant-a", "user-a")
    entry = CacheEntry("tenant-a", (("policy", 2),), "合成制度答案")
    revisions = {("tenant-a", "policy"): 2}
    assert cached_answer(identity, entry, {identity: {"policy"}}, revisions) == "合成制度答案"
    assert cached_answer(identity, entry, {identity: set()}, revisions) is None
    action = make_action("tenant-a", "draft-1", "send", {"recipient": "synthetic-a"}, 4)
    approval = Approval(identity, action, 100)
    policy = dict(allowed={("draft-1", "send")}, current_permission_epoch=4,
                  policy_available=True, now=50, approval=approval)
    assert tool_decision(identity, action, **policy) == "allow"
    changed = make_action("tenant-a", "draft-1", "send", {"recipient": "synthetic-b"}, 4)
    assert tool_decision(identity, changed, **policy) == "deny_approval"
    window = dict(request_count=10, observed_minutes=5, p95_ms=1000, error_rate=0,
                  critical_incident=False, acl_current=True, rollback_ready=True)
    assert release_decision(**window) == "observe"
    assert release_decision(**{**window, "critical_incident": True}) == "stop_and_contain"
    print(json.dumps({"kind": "synthetic_offline_only", "poc": report,
                      "bid_scores": [float(bid_score(60, 100, 90)),
                                     float(bid_score(62, 110, 90))],
                      "cache_revocation": "denied", "changed_approval": "denied",
                      "small_canary": "observe", "critical_incident": "stop_and_contain"},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
