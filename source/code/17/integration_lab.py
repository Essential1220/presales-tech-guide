"""第17篇合并离线实验：只处理虚构对象，不启动服务、不访问网络。

这是机制演示，不是认证 SDK：claims 必须已由真实协议库验签/验证后才可使用；
本模块没有 JWT 解码/验签、SAML XML、SCIM HTTP 或真实会话实现。
SQLite 仅在内存中；锁只覆盖单进程，不证明跨节点/跨系统“恰好一次”。
HMAC 使用明确标记的教学编码，不是 RFC 9421 线格式，不能用于生产互通。
"""
from dataclasses import dataclass, field
import base64
import hashlib
import hmac
import json
import math
import re
import secrets
import sqlite3
from threading import Lock, RLock
from typing import Mapping
from urllib.parse import urlsplit


@dataclass(frozen=True)
class Principal:
    tenant: str
    subject: str
    roles: frozenset[str]
    groups: frozenset[str]
    active: bool
    version: int  # 本例的授权快照版本，不是 SCIM ETag 的数值


@dataclass(frozen=True)
class Resource:
    tenant: str
    object_id: str
    owner: str
    groups: frozenset[str]
    policy_version: int  # 演示简化为同一授权快照版本


ROLE_ACTIONS = {
    "employee": frozenset({"read", "create_ticket"}),
    "manager": frozenset({"read", "create_ticket", "export"}),
}


def permit(p: Principal, resource: Resource, action: str) -> bool:
    """输入主体来自可信认证/目录，资源归属来自服务端，不接受浏览器指定角色。"""
    return bool(p.active and p.tenant == resource.tenant
                and p.version == resource.policy_version
                and any(action in ROLE_ACTIONS.get(role, ()) for role in p.roles)
                and (p.subject == resource.owner or p.groups & resource.groups))


def select_context(p, candidates, top_k=2, min_score=1):
    """离线分数仅用于展示：先强制授权，再按相关性选取，未授权正文不返回。"""
    readable = [(resource, score, text) for resource, score, text in candidates
                if permit(p, resource, "read") and score >= min_score]
    return [(resource.object_id, text) for resource, _, text in
            sorted(readable, key=lambda item: -item[1])[:top_k]]


class Conflict(ValueError):
    pass


def encode_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


class TicketStore:
    """同步创建：工单、幂等结果、outbox 同事务；消费者 inbox/投影同事务。"""
    def __init__(self):
        self.db = sqlite3.connect(":memory:", check_same_thread=False)
        self.lock = RLock()  # 保护共享连接，不是跨实例分布式锁
        self.db.executescript('''
            CREATE TABLE tickets(id INTEGER PRIMARY KEY AUTOINCREMENT,
              tenant TEXT, subject TEXT, order_id TEXT, title TEXT);
            CREATE TABLE idem(tenant TEXT, subject TEXT, operation TEXT,
              key TEXT, digest TEXT, ticket TEXT,
              PRIMARY KEY(tenant, subject, operation, key));
            CREATE TABLE outbox(event_id TEXT PRIMARY KEY, payload TEXT);
            CREATE TABLE inbox(tenant TEXT, event_id TEXT, digest TEXT,
              PRIMARY KEY(tenant, event_id));
            CREATE TABLE projection(tenant TEXT, ticket TEXT, version INTEGER,
              status TEXT, PRIMARY KEY(tenant, ticket));
        ''')

    def close(self):
        self.db.close()

    def submit(self, p, resource, key, body, *, fail_before_commit=False):
        # 实际系统每次都须重新解析可信会话；旧结果也不能绕过当前授权。
        if not permit(p, resource, "create_ticket"):
            raise PermissionError("forbidden")
        if (not isinstance(key, str) or not 1 <= len(key) <= 100
                or not isinstance(body, dict) or set(body) != {"order_id", "title"}
                or body["order_id"] != resource.object_id
                or not isinstance(body["title"], str) or not 1 <= len(body["title"]) <= 200):
            raise ValueError("invalid ticket input")
        digest = hashlib.sha256(encode_json(body)).hexdigest()
        scope = (p.tenant, p.subject, "POST /v1/tickets", key)
        with self.lock, self.db:
            self.db.execute("BEGIN IMMEDIATE")
            inserted = self.db.execute(
                "INSERT INTO idem VALUES(?,?,?,?,?,NULL) ON CONFLICT DO NOTHING",
                (*scope, digest)).rowcount
            if not inserted:
                old_digest, ticket = self.db.execute(
                    "SELECT digest,ticket FROM idem WHERE tenant=? AND subject=? AND operation=? AND key=?",
                    scope).fetchone()
                if digest != old_digest:
                    raise Conflict("same key, different request")
                return ticket
            row = self.db.execute("INSERT INTO tickets(tenant,subject,order_id,title) VALUES(?,?,?,?)",
                                  (p.tenant, p.subject, body["order_id"], body["title"]))
            ticket = f"T-{row.lastrowid:02d}"
            self.db.execute("UPDATE idem SET ticket=? WHERE tenant=? AND subject=? AND operation=? AND key=?",
                            (ticket, *scope))
            event = {"event_id": f"EV-{row.lastrowid:02d}", "type": "ticket.snapshot.v1",
                     "tenant": p.tenant, "ticket": ticket, "version": 1, "status": "OPEN"}
            self.db.execute("INSERT INTO outbox VALUES(?,?)",
                            (event["event_id"], encode_json(event).decode("utf-8")))
            if fail_before_commit:
                raise RuntimeError("offline precommit fault")
            return ticket

    def counts(self):
        with self.lock:
            return tuple(self.db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                         for table in ("tickets", "idem", "outbox"))  # 固定表名，不是外部输入

    def events(self):
        with self.lock:
            return [json.loads(row[0]) for row in self.db.execute("SELECT payload FROM outbox ORDER BY event_id")]

    def consume(self, event, expected_tenant, *, fail_before_commit=False):
        # 假设消息来源已验证。只实现完整状态快照，不可用来丢弃“余额加10”增量事件。
        if (not isinstance(event, dict) or set(event) !=
                {"event_id", "type", "tenant", "ticket", "version", "status"}
                or event["type"] != "ticket.snapshot.v1" or type(event["version"]) is not int
                or event["version"] < 1 or event["status"] not in {"OPEN", "CLOSED"}
                or any(not isinstance(event[k], str) or not 1 <= len(event[k]) <= 100
                       for k in ("event_id", "tenant", "ticket"))):
            raise ValueError("invalid event")
        if event["tenant"] != expected_tenant:
            raise PermissionError("wrong event tenant")
        digest = hashlib.sha256(encode_json(event)).hexdigest()
        with self.lock, self.db:
            self.db.execute("BEGIN IMMEDIATE")
            inserted = self.db.execute("INSERT INTO inbox VALUES(?,?,?) ON CONFLICT DO NOTHING",
                                      (expected_tenant, event["event_id"], digest)).rowcount
            if not inserted:
                old = self.db.execute("SELECT digest FROM inbox WHERE tenant=? AND event_id=?",
                                      (expected_tenant, event["event_id"])).fetchone()[0]
                if old != digest:
                    raise Conflict("event ID reused with different content")
                return "duplicate"
            current = self.projection(expected_tenant, event["ticket"])
            if (current is not None and event["version"] == current[0]
                    and event["status"] != current[1]):
                raise Conflict("same object version, different state")
            outcome = "stale"
            if current is None or event["version"] > current[0]:
                self.db.execute('''INSERT INTO projection VALUES(?,?,?,?)
                    ON CONFLICT(tenant,ticket) DO UPDATE SET version=excluded.version,status=excluded.status''',
                    (expected_tenant, event["ticket"], event["version"], event["status"]))
                outcome = "applied"
            if fail_before_commit:
                raise RuntimeError("offline consumer fault")
            return outcome

    def projection(self, tenant, ticket):
        with self.lock:
            return self.db.execute("SELECT version,status FROM projection WHERE tenant=? AND ticket=?",
                                   (tenant, ticket)).fetchone()


@dataclass(frozen=True)
class Attempt:
    status: int  # 0 模拟连接/读取失败或超时；不执行任何 HTTP 请求
    duration_ms: int
    retry_after_ms: int = 0  # 假设已完成 Retry-After 日期/秒数解析
    error_code: str = ""  # 只模拟契约中明确的终止错误，不联系任何供应商 API


@dataclass(frozen=True)
class RetryResult:
    attempts: int
    elapsed_ms: int
    outcome: str
    allowances_ms: tuple[int, ...]


def simulate_retry(attempts, *, budget_ms=8000, per_attempt_ms=3000,
                   max_attempts=3, jitter_fractions=None, retry_safe=True):
    """虚拟时钟：含调用和退避的共同截止时间，不 sleep、不伪称真实 HTTP timeout。"""
    if any(type(value) is not int or value <= 0
           for value in (budget_ms, per_attempt_ms, max_attempts)):
        raise ValueError("budgets and attempt limit must be positive integers")
    elapsed, allowances = 0, []
    fractions = iter(jitter_fractions if jitter_fractions is not None else [0.5] * max_attempts)
    def result(outcome):
        return RetryResult(len(allowances), elapsed, outcome, tuple(allowances))
    for attempt in attempts:
        if (type(attempt.status) is not int
                or (attempt.status != 0 and not 100 <= attempt.status <= 599)
                or any(type(value) is not int or value < 0
                       for value in (attempt.duration_ms, attempt.retry_after_ms))
                or not isinstance(attempt.error_code, str)):
            raise ValueError("invalid simulated attempt")
        if len(allowances) >= max_attempts:
            return result("attempt_limit")
        remaining = budget_ms - elapsed
        if remaining <= 0:
            return result("deadline")
        allowance = min(per_attempt_ms, remaining)
        allowances.append(allowance)
        elapsed += min(attempt.duration_ms, allowance)
        status = 0 if attempt.duration_ms >= allowance else attempt.status
        if status != 0 and attempt.error_code in {"quota_exhausted", "insufficient_quota"}:
            return result("stop")
        if 200 <= status < 300:
            return result("success")
        if status not in {0, 429, 502, 503, 504}:
            return result("stop")
        if not retry_safe:
            return result("unknown")
        if elapsed >= budget_ms:
            return result("deadline")
        if len(allowances) >= max_attempts:
            return result("attempt_limit")
        fraction = next(fractions, 0.5)
        if not 0 <= fraction <= 1:
            raise ValueError("jitter fraction must be between 0 and 1")
        ceiling = min(1600, 400 * 2 ** (len(allowances) - 1))
        delay = max(attempt.retry_after_ms, int(ceiling * fraction))
        if delay >= budget_ms - elapsed:
            return result("budget")  # 不缩短服务端要求的等待，也不再发请求
        elapsed += delay
    return result("exhausted")


ISSUER = "https://localhost:9443/idp"
CLIENT_ID = "assistant-web"


def pkce_s256(verifier):
    if not re.fullmatch(r"[A-Za-z0-9._~-]{43,128}", verifier):
        raise ValueError("invalid PKCE verifier")
    return base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest()).rstrip(b"=").decode()


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _common_claims(claims, audience, now):
    # 此处只检查声明；真实 JWT 的签名、允许算法、可信密钥须由协议库先检查。
    aud = claims.get("aud")
    audiences = [aud] if isinstance(aud, str) else aud
    if (claims.get("iss") != ISSUER or not isinstance(audiences, list)
            or not audiences or any(a != audience for a in audiences)
            or not isinstance(claims.get("sub"), str) or not claims["sub"]
            or not claims["sub"].isascii() or len(claims["sub"]) > 255
            or not _number(claims.get("exp")) or now >= claims["exp"]
            or ("nbf" in claims and (not _number(claims["nbf"]) or now < claims["nbf"]))):
        raise PermissionError("invalid claims")


def validate_id_claims(verified_claims, expected_nonce, now):
    """仅是验签后的教学检查；不能用这个函数认证浏览器传来的 JSON。"""
    _common_claims(verified_claims, CLIENT_ID, now)
    if (not _number(verified_claims.get("iat")) or verified_claims["iat"] > now
            or verified_claims.get("nonce") != expected_nonce
            or ("azp" in verified_claims and verified_claims["azp"] != CLIENT_ID)):
        raise PermissionError("invalid ID claims")
    return verified_claims["iss"], verified_claims["sub"]


def validate_access_claims(verified_claims, verified_type, required_scope, now):
    """本例自定 JWT access token 配置要求 at+jwt，不是所有 access token 都是 JWT。"""
    _common_claims(verified_claims, "ticket-api", now)
    scopes = verified_claims.get("scope")
    if verified_type != "at+jwt" or not isinstance(scopes, str) or required_scope not in scopes.split():
        raise PermissionError("wrong token kind or scope")


@dataclass
class LoginTransaction:
    state: str
    nonce: str
    browser_session: str
    expires: int
    used: bool = False
    lock: Lock = field(default_factory=Lock, repr=False)

    def finish(self, browser_session, state, verified_claims, now):
        with self.lock:
            if (self.used or now >= self.expires or browser_session != self.browser_session
                    or not hmac.compare_digest(state, self.state)):
                raise PermissionError("invalid login transaction")
            self.used = True  # 本次事务只消费一次；失败后重新发起，不重复使用旧回调
            return validate_id_claims(verified_claims, self.nonce, now)


class Directory:
    """演示连接器的单调版本策略；不是 SCIM 服务器，版本不是可排序的 ETag。"""
    def __init__(self):
        self.users, self.sessions = {}, {}
        self.lock = RLock()

    def apply_snapshot(self, principal):
        key = (principal.tenant, principal.subject)
        with self.lock:
            old = self.users.get(key)
            if old and principal.version == old.version and principal != old:
                raise Conflict("same source version, different identity state")
            if old and principal.version <= old.version:
                return False
            self.users[key] = principal
            return True

    def open_session(self, sid, tenant, subject):
        with self.lock:
            p = self.users.get((tenant, subject))
            if p is None or not p.active:
                raise PermissionError("inactive user")
            self.sessions[sid] = (tenant, subject, p.version)

    def resolve_session(self, sid):
        with self.lock:
            session = self.sessions.get(sid)
            p = self.users.get(session[:2]) if session else None
            if p is None or not p.active or p.version != session[2]:
                raise PermissionError("session revoked")
            return p


@dataclass(frozen=True)
class SignedRequest:
    kid: str
    tenant: str
    method: str
    target: str
    content_type: str
    idempotency_key: str
    created: int
    nonce: str
    body: bytes


@dataclass(frozen=True)
class KeyRecord:
    secret: bytes
    tenant: str
    expires: int
    active: bool = True


def signature_base(request):
    r = request
    # 固定顺序 JSON 数组避免直接拼接产生字段歧义；绝不是 RFC 9421 编码。
    return encode_json(["part17-offline-v1", r.kid, r.tenant, r.method, r.target,
                        r.content_type, r.idempotency_key, r.created, r.nonce,
                        hashlib.sha256(r.body).hexdigest()])


def sign_request(request, secret):
    return hmac.new(secret, signature_base(request), hashlib.sha256).hexdigest()


class ReplayGuard:
    def __init__(self):
        self.seen, self.lock = {}, Lock()

    def consume(self, kid, nonce, expires, now):
        with self.lock:
            self.seen = {key: end for key, end in self.seen.items() if end > now}
            key = (kid, nonce)
            if key in self.seen:
                raise PermissionError("replay")
            self.seen[key] = expires


def verify_request(request, signature, keys: Mapping[str, KeyRecord], guard, now):
    r = request
    key = keys.get(r.kid)  # 只能使用本地可信映射，不从消息携带的网址下载密钥
    target = urlsplit(r.target)
    if (key is None or not key.active or key.tenant != r.tenant or now >= key.expires
            or type(r.created) is not int or r.created > now + 5 or now >= r.created + 300
            or not isinstance(r.nonce, str) or not 1 <= len(r.nonce) <= 100
            or target.scheme != "https" or target.hostname != "localhost"
            or target.port != 9443 or target.username or target.password or target.fragment
            or not isinstance(signature, str) or not re.fullmatch(r"[0-9a-f]{64}", signature)):
        raise PermissionError("invalid signed request")
    if not hmac.compare_digest(sign_request(r, key.secret), signature):
        raise PermissionError("bad signature")
    guard.consume(r.kid, r.nonce, r.created + 300, now)  # 验签成功后原子消费


def main():
    p = Principal("A", "U-17", frozenset({"employee"}), frozenset({"P-17"}), True, 7)
    resource = Resource("A", "O-17", "U-17", frozenset({"P-17"}), 7)
    store = TicketStore()
    try:
        body = {"order_id": "O-17", "title": "查询交付"}
        first = store.submit(p, resource, "K-17", body)
        retry = store.submit(p, resource, "K-17", body)
        event = store.events()[0]
        print("工单与重试:", first, retry, "工单/幂等/outbox:", store.counts())
        print("事件投递:", store.consume(event, "A"), store.consume(event, "A"))
    finally:
        store.close()
    result = simulate_retry([Attempt(0, 5000)] * 3, jitter_fractions=[1, 1])
    print("超时预算:", result)
    secret = secrets.token_bytes(32)
    request = SignedRequest("demo-v1", "A", "POST", "https://localhost:9443/v1/tickets",
                            "application/json", "K-17", 1000, "nonce-17", b"{}")
    guard = ReplayGuard()
    keys = {"demo-v1": KeyRecord(secret, "A", 2000)}
    signature = sign_request(request, secret)
    verify_request(request, signature, keys, guard, 1001)
    try:
        verify_request(request, signature, keys, guard, 1002)
    except PermissionError:
        print("签名消息: 首次通过，原消息重放拒绝（未访问 localhost）")


if __name__ == "__main__":
    main()
