"""第18篇离线机制实验：合成候选排序、权限、指标、成本和内存幂等。

只使用标准库，不读取凭据、不访问网络、不下载模型、不生成磁盘业务记录。
候选排名是输入夹具，不是向量召回；evidence_ready不代表答案正确。
DraftLedger只演示单进程原子去重，不提供重启恢复或真实CRM投递保证。
"""
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from fractions import Fraction
import hashlib
import json
import math
from threading import Lock
import time
import tracemalloc


@dataclass(frozen=True)
class Principal:
    # 由可信会话解析，不接受模型或请求正文指定身份/权限。
    tenant: str
    user: str
    groups: frozenset[str]
    policy_version: int
    scopes: frozenset[str]
    customer_ids: frozenset[str]
    active: bool = True


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    tenant: str
    version: str
    acl_version: int
    groups: frozenset[str]
    since: date
    until: date
    text: str
    deleted: bool = False


def positive_int(value):
    if type(value) is not int or value <= 0:
        raise ValueError("expected positive integer")


def readable(principal, chunk, as_of):
    """简化组ACL：策略版本不一致时拒绝；有效区间为[since, until)。"""
    return (principal.active and "knowledge:read" in principal.scopes
            and principal.tenant == chunk.tenant
            and principal.policy_version == chunk.acl_version
            and bool(principal.groups & chunk.groups)
            and not chunk.deleted and chunk.since <= as_of < chunk.until)


def fuse(principal, chunks, rankings, as_of, constant=60, top_k=3):
    """先过滤、每路去重并重新编号，再做等权RRF；同分按ID稳定排序。

    rankings是服务端受控检索器给出的有限ID列表，不是用户输入的任意列表。
    本函数不实现候选生成、跨文档重排或真实数据库权限谓词。
    """
    positive_int(constant)
    positive_int(top_k)
    scores = {}
    for ranking in rankings:
        seen = set()
        rank = 0
        for identifier in ranking:
            if identifier in seen:
                continue
            seen.add(identifier)
            item = chunks.get(identifier)
            if item is None or not readable(principal, item, as_of):
                continue
            rank += 1
            scores[identifier] = scores.get(identifier, Fraction()) + Fraction(1, constant + rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[:top_k]


def evidence_packet(principal, chunks, rankings, as_of, required, top_k=3):
    """只验证合成题预设的必要条款是否齐全，不用模型推断必要证据。

    失败返回不包含缺失ID或受限资料；生产中证据充分性必须另行评估。
    """
    if not required:
        raise ValueError("fixture must declare required evidence")
    ranked = fuse(principal, chunks, rankings, as_of, top_k=top_k)
    available = {identifier for identifier, _ in ranked}
    state = ("no_evidence" if not ranked else
             "evidence_ready" if required <= available else "insufficient_evidence")
    selected = [chunks[identifier] for identifier, _ in ranked] if state == "evidence_ready" else []
    return {"state": state, "citations": [f"{item.chunk_id}@{item.version}" for item in selected],
            "extracts": [item.text for item in selected]}


def retrieval_metrics(rows, k):
    """相关集合已按测试身份、时间标注；空集合题单列，不能把0/0当1。"""
    positive_int(k)
    recalls, found_total, relevant_total, hit, no_answer = [], 0, 0, 0, 0
    for relevant, ranking in rows:
        if not relevant:
            no_answer += 1
            continue
        found = len(set(ranking[:k]) & relevant)
        recalls.append(Fraction(found, len(relevant)))
        found_total += found
        relevant_total += len(relevant)
        hit += int(found > 0)
    n = len(recalls)
    return {"answerable": n, "no_answer": no_answer,
            "hit": Fraction(hit, n) if n else None,
            "macro_recall": sum(recalls, Fraction()) / n if n else None,
            "micro_recall": Fraction(found_total, relevant_total) if n else None}


def request_cost(calls, input_per_million, output_per_million, tool_cost=Decimal("0")):
    """calls包含实际发生的全部调用（含失败时已计费token）；单价为假设值。"""
    for price in (input_per_million, output_per_million, tool_cost):
        if not isinstance(price, Decimal) or not price.is_finite() or price < 0:
            raise ValueError("prices must be finite nonnegative Decimal")
    input_tokens = output_tokens = 0
    for prompt, completion in calls:
        if any(type(value) is not int or value < 0 for value in (prompt, completion)):
            raise ValueError("token counts must be nonnegative integers")
        input_tokens += prompt
        output_tokens += completion
    return ((input_tokens * input_per_million + output_tokens * output_per_million)
            / Decimal("1000000") + tool_cost)


def vector_bytes(count, dimensions, bytes_per_scalar):
    for value in (count, dimensions, bytes_per_scalar):
        positive_int(value)
    return count * dimensions * bytes_per_scalar


def context_slots(window, reserved_output, other_input, chunk_tokens):
    for value in (window, reserved_output, other_input, chunk_tokens):
        positive_int(value)
    remaining = window - reserved_output - other_input
    if remaining < 0:
        raise ValueError("context budget exceeded before adding evidence")
    return remaining // chunk_tokens


def route_intent(raw):
    """校验上游JSON夹具；None代表服务失败，不执行分类模型或工具。"""
    if raw is None:
        return {"state": "service_error", "intent": None}
    try:
        value = json.loads(raw)
    except (ValueError, TypeError):
        return {"state": "invalid_result", "intent": None}
    if not isinstance(value, dict) or set(value) != {"intent", "confidence", "entities", "reason"}:
        return {"state": "invalid_result", "intent": None}
    confidence = value["confidence"]
    if (not isinstance(value["intent"], str)
            or value["intent"] not in {"consult", "complaint", "transaction", "chat"}
            or type(confidence) not in (int, float) or not 0 <= confidence <= 1
            or not math.isfinite(confidence)
            or not isinstance(value["entities"], list)
            or any(not isinstance(item, str) or not item.strip() for item in value["entities"])
            or not isinstance(value["reason"], str) or not value["reason"].strip()):
        return {"state": "invalid_result", "intent": None}
    intent = value["intent"]
    state = ("human_review" if intent in {"transaction", "complaint"} else
             "clarify" if confidence < 0.8 else "ready")
    return {"state": state, "intent": intent}


class Conflict(ValueError):
    pass


class DraftLedger:
    """只在内存登记草稿ID，绝不发送消息；进程退出后幂等记录消失。

    approved由测试模拟可信审批结果，不是可接受的生产鉴权凭证。
    生产审批须绑定主体、资源、动作、载荷摘要、版本和有效期。
    """
    def __init__(self):
        self._records = {}
        self._lock = Lock()

    @property
    def count(self):
        with self._lock:
            return len(self._records)

    def submit(self, principal, key, body, *, approved=False, fail_before_commit=False):
        if (not isinstance(key, str) or not key.strip() or len(key) > 128
                or not isinstance(body, dict) or set(body) != {"customer_id", "text"}
                or any(not isinstance(value, str) or not value.strip() for value in body.values())
                or len(body["text"]) > 2000):
            raise ValueError("invalid draft payload or key")
        # 必须先鉴权，不能先把旧结果返给权限已撤销的调用方。
        if (not principal.active or "draft:write" not in principal.scopes
                or body["customer_id"] not in principal.customer_ids or approved is not True):
            raise PermissionError("draft write not authorized")
        scope = (principal.tenant, principal.user, key)
        digest = hashlib.sha256(json.dumps(body, ensure_ascii=False, sort_keys=True,
                                          separators=(",", ":")).encode("utf-8")).hexdigest()
        with self._lock:
            old = self._records.get(scope)
            if old:
                if old[0] != digest:
                    raise Conflict("same key with different payload")
                return old[1]
            if fail_before_commit:
                raise RuntimeError("injected failure before memory commit")
            identifier = f"D-{len(self._records) + 1:02d}"
            self._records[scope] = (digest, identifier)
            return identifier


def demo():
    # 只测本次小型Python工作负载；不是模型、数据库性能或进程RSS。
    tracemalloc.start()
    started = time.process_time()
    principal = Principal("T18", "U18", frozenset({"finance"}), 7,
                          frozenset({"knowledge:read"}), frozenset())
    docs = {key: Chunk(key, "T18", "v1", 7, frozenset({"finance"}),
                      date(2026, 1, 1), date(2027, 1, 1), text)
            for key, text in (("A", "合成制度：普通报销单笔超过500元需主管审批。"),
                              ("B", "合成制度：差旅报销另依差旅制度，不适用此阈值。"))}
    today = date(2026, 11, 24)
    packet = evidence_packet(principal, docs, [["A", "B"], ["B", "A"]], today, {"A", "B"})
    insufficient = evidence_packet(principal, docs, [["A"]], today, {"A", "B"})
    rows = [({"A", "B"}, ["A", "C", "D"]), ({"E"}, ["E"]),
            ({"F", "G", "H"}, ["F", "G", "X"]), (set(), [])]
    metrics = retrieval_metrics(rows, 3)
    cost = request_cost([(300, 40), (2200, 300), (2600, 80)],
                        Decimal("2"), Decimal("8"), Decimal("0.003"))
    result = {"mode": "offline_synthetic", "evidence": packet, "insufficient": insufficient,
              "rrf_scores": {identifier: str(score) for identifier, score in
                             fuse(principal, docs, [["A", "B"], ["B", "A"]], today)},
              "metrics": {key: str(value) if isinstance(value, Fraction) else value
                          for key, value in metrics.items()},
              "request_cost_yuan": str(cost), "vector_bytes": vector_bytes(100000, 1024, 4),
              "context_slots": context_slots(8192, 1024, 512 + 128 + 2048, 512)}
    result["cpu_ms"] = round((time.process_time() - started) * 1000, 3)
    result["peak_python_bytes"] = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    demo()
