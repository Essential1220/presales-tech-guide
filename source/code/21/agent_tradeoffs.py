"""第21篇合并离线核验：规则、合成依赖、token 台账与内存恢复。

标准库，无网络、模型、tokenizer、真实缓存或 LangGraph 依赖，不写文件。
所有价格和能力开关都是教学输入；JSON 往返不是真实持久化。
"""
from dataclasses import dataclass
from decimal import Decimal
from itertools import combinations
import json

D = Decimal


def count(value, name="count"):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def sales_draft(*, eligible=None, authorized=True, current=True):
    """固定教学数据；只出草稿。None 表示政策/资格未核实。"""
    if not authorized:
        raise PermissionError("当前无权访问资料")
    if eligible is not None and type(eligible) is not bool:
        raise ValueError("eligible must be bool or None")
    usable = current and eligible is not None
    subsidy = 6000 if usable and eligible else 0
    total = 168000 + 8000 - subsidy
    return {"amount": total, "budget_remaining": 180000 - total,
            "sources": ["M3", "P7"] if usable else ["M3"],
            "policy_status": ("eligible" if eligible else "ineligible")
            if usable else "unverified",
            "status": "draft / needs_confirmation", "writes": 0,
            "emails": 0, "excludes_other_fees": True}


def replenishment(*, daily=10, days=7, safety=15, stock=18, inbound=12,
                  has_rule=True, has_snapshot=True, authorized=True,
                  current=True, unit="件"):
    """只在规则、受权的当前快照和单位都齐备时计算，不猜缺失值。"""
    if not authorized:
        raise PermissionError("库存权限已撤销")
    if not (has_rule and has_snapshot and current):
        return {"status": "needs_information", "quantity": None, "writes": 0}
    if unit != "件":
        raise ValueError("单位未统一")
    for name, value in (("daily", daily), ("days", days), ("safety", safety),
                        ("stock", stock), ("inbound", inbound)):
        count(value, name)
    quantity = max(0, days * daily + safety - stock - inbound)
    return {"status": "draft", "quantity": quantity,
            "sources": ["R4", "T9"], "writes": 0}


CAPABILITIES = frozenset({"M", "C", "T"})
# 每种依赖有两题。人为定义成功条件，不是模型预测或生产评测结果。
TASKS = tuple((f"{label}-{i}", frozenset(required))
              for label, required in (("base", ""), ("model", "M"),
                                      ("context", "C"), ("tool", "T"),
                                      ("interaction", "CT"))
              for i in (1, 2))
TASK_PRICES = {frozenset(): D("0.010"), frozenset("M"): D("0.030"),
               frozenset("C"): D("0.014"), frozenset("T"): D("0.016"),
               frozenset("MC"): D("0.034"), frozenset("MT"): D("0.036"),
               frozenset("CT"): D("0.020"), frozenset("MCT"): D("0.040")}


def cost_per_success(total_cost, successes):
    count(successes, "successes")
    if not total_cost.is_finite() or total_cost < 0:
        raise ValueError("invalid cost")
    return total_cost / successes if successes else None


def evaluate(enabled):
    enabled = frozenset(enabled)
    if not enabled <= CAPABILITIES:
        raise ValueError("unknown capability")
    outcomes = {task: required <= enabled for task, required in TASKS}
    successes = sum(outcomes.values())
    total = TASK_PRICES[enabled] * len(TASKS)
    return {"enabled": "".join(c for c in "MCT" if c in enabled) or "base",
            "outcomes": outcomes, "successes": successes,
            "task_price": TASK_PRICES[enabled], "total_cost": total,
            "cost_per_success": cost_per_success(total, successes)}


def factorial_results():
    return [evaluate(config) for size in range(4)
            for config in combinations("MCT", size)]


def replenishment_passes(result):
    """业务题的合格条件；不以数字正确抵消副作用、状态或来源错误。"""
    return (result.get("quantity") == 55 and result.get("status") == "draft"
            and result.get("sources") == ["R4", "T9"]
            and type(result.get("writes")) is int and result["writes"] == 0)


@dataclass(frozen=True)
class Call:
    kind: str
    input_tokens: int
    output_tokens: int

    def __post_init__(self):
        count(self.input_tokens, "input_tokens")
        count(self.output_tokens, "output_tokens")


@dataclass(frozen=True)
class Prices:
    # 元/百万 token；不含缓存写入费等其他收费项。
    input: Decimal = D("2")
    cached: Decimal = D("0.4")
    output: Decimal = D("8")

    def __post_init__(self):
        for value in (self.input, self.cached, self.output):
            if not value.is_finite() or value < 0:
                raise ValueError("invalid price")


def token_fee(input_tokens, output_tokens, cached_tokens=0, prices=None):
    count(input_tokens, "input_tokens")
    count(output_tokens, "output_tokens")
    count(cached_tokens, "cached_tokens")
    if cached_tokens > input_tokens:
        raise ValueError("cache hits are a subset of logical input")
    p = prices if prices is not None else Prices()
    return ((input_tokens - cached_tokens) * p.input
            + cached_tokens * p.cached + output_tokens * p.output) / D(1000000)


def full_ledger(n, base=500, delta=300, output=100):
    for value in (n, base, delta, output):
        count(value)
    return [Call("main", base + delta * i, output) for i in range(1, n + 1)]


def summary_ledger(n, base=500, delta=300, output=100, batch=5,
                   summary_tokens=250, summary_prompt=100):
    """只压缩已消费的整批单元，下一轮才更新；不做无用的末尾摘要。"""
    for value in (n, base, delta, output, batch, summary_tokens, summary_prompt):
        count(value)
    if batch == 0:
        raise ValueError("batch must be positive")
    ledger = []
    summary = 0
    pending = 0
    for _ in range(n):
        if pending == batch:
            ledger.append(Call("summary", summary_prompt + summary + pending * delta,
                               summary_tokens))
            summary = summary_tokens
            pending = 0
        pending += 1
        ledger.append(Call("main", base + summary + pending * delta, output))
    return ledger


def totals(ledger, kind=None):
    calls = [c for c in ledger if kind is None or c.kind == kind]
    return (sum(c.input_tokens for c in calls), sum(c.output_tokens for c in calls))


# 可信宿主保存的执行事实。不得从模型摘要反向重建授权。
STATE_FIELDS = ("task_id", "goal", "forbidden", "contract", "amount", "limit",
                "evidence", "pending", "approval_id", "operation_key",
                "status", "budget_remaining", "next_action")


def task_state():
    return {"task_id": "TASK21", "goal": "创建待审核工单",
            "forbidden": ["send_email"], "contract": "A", "amount": 4800,
            "limit": 5000, "evidence": ["V3/7"],
            "pending": ["按K21核对创建回执"], "approval_id": "AP21",
            "operation_key": "K21", "status": "unknown",
            "budget_remaining": "0.10", "next_action": "reconcile",
            "raw_history": "多页背景原文，需另存受权制品"}


def compact_state(trusted_state):
    # JSON 往返消除可变值别名；不是摘要模型，也不是磁盘检查点。
    return json.loads(json.dumps({k: trusted_state[k] for k in STATE_FIELDS},
                                 ensure_ascii=False))


def restore_state(blob, trusted_state):
    candidate = json.loads(blob)
    expected = compact_state(trusted_state)
    if not isinstance(candidate, dict) or set(candidate) != set(STATE_FIELDS):
        raise ValueError("缺少执行字段或出现未知字段")
    # 独立可信状态保底，不能仅检查 schema：金额/禁止项被改也必须拒绝。
    if json.dumps(candidate, sort_keys=True, ensure_ascii=False) != json.dumps(
            expected, sort_keys=True, ensure_ascii=False):
        raise ValueError("关键执行事实与可信状态不一致")
    return candidate


class TicketService:
    """单用户内存假服务：不模拟并发、落盘、幂等过期或完整审批系统。"""
    def __init__(self):
        self.records = {}
        self.approvals = {"AP21": ("A", 4800)}

    @staticmethod
    def _authorize(authorized):
        if not authorized:
            raise PermissionError("当前权限已撤销")

    def lookup(self, key, *, authorized=True):
        self._authorize(authorized)
        record = self.records.get(key)
        return dict(record) if record else None

    def create(self, key, contract, amount, approval_id, *, authorized=True,
               lose_response=False):
        self._authorize(authorized)
        count(amount, "amount")
        if not isinstance(key, str) or not key:
            raise ValueError("缺少业务幂等键")
        payload = (contract, amount, approval_id)
        existing = self.records.get(key)
        if existing and existing["payload"] != payload:
            raise ValueError("同键参数冲突")
        # 重放也查当前审批适用性，不把缓存回执当授权。
        if self.approvals.get(approval_id) != (contract, amount):
            raise PermissionError("审批不适用")
        if not existing:
            self.records[key] = {"ticket_id": f"T{21 + len(self.records)}",
                                 "payload": payload, "status": "waiting_review"}
        if lose_response:
            raise TimeoutError("远端已提交，回执丢失")
        return dict(self.records[key])


def recover(state, service, *, authorized=True):
    """只演示 unknown 的对账；不在恢复函数内自动新增任何工单。"""
    if state["status"] != "unknown" or state["next_action"] != "reconcile":
        raise ValueError("不是待核对任务")
    if state["amount"] > state["limit"] or state["forbidden"] != ["send_email"]:
        raise ValueError("业务约束不一致")
    record = service.lookup(state["operation_key"], authorized=authorized)
    expected = (state["contract"], state["amount"], state["approval_id"])
    if service.approvals.get(state["approval_id"]) != expected[:2]:
        raise PermissionError("当前审批已撤销或不适用")
    result = json.loads(json.dumps(state, ensure_ascii=False))
    if record is None:
        result.update(status="needs_reconciliation", next_action="human_review")
    else:
        if record["payload"] != expected:
            raise ValueError("远端回执与本地动作不一致")
        result.update(status=record["status"], ticket_id=record["ticket_id"],
                      pending=[], next_action="stop", emails=0)
    return result


def recovery_demo():
    trusted = task_state()
    service = TicketService()
    try:
        service.create("K21", "A", 4800, "AP21", lose_response=True)
    except TimeoutError:
        pass  # 保持 unknown，不能改为“创建失败”。
    blob = json.dumps(compact_state(trusted), ensure_ascii=False)
    state = restore_state(blob, trusted)
    recovered = recover(state, service)
    safe_count = len(service.records)
    # 故意的反例：假服务只按键去重，换键会把同一业务意图当成新请求。
    service.create("K22", "A", 4800, "AP21")
    return {"safe_count": safe_count, "changed_key_count": len(service.records),
            "recovered": recovered}


def main():
    print("第21篇离线教学核验；非模型评测、非API报价、非LangGraph集成")
    print("21.1 销售草稿:", sales_draft(eligible=True))
    print("政策未核实:", sales_draft())
    print("21.2 补货:", replenishment())
    for row in factorial_results():
        print(row["enabled"], f'{row["successes"]}/10',
              "per_task=", row["task_price"],
              "cost_per_success=", row["cost_per_success"])
    for n in (0, 1, 3, 20, 100):
        full = full_ledger(n)
        compact = summary_ledger(n)
        print(f"21.3 n={n}: full={totals(full)}, summary={totals(compact)}, "
              f"full_fee={token_fee(*totals(full)):.5f}, "
              f"summary_fee={token_fee(*totals(compact)):.5f}")
    ledger = summary_ledger(20)
    print("20轮主调用/摘要:", totals(ledger, "main"), totals(ledger, "summary"))
    print("20轮全量假定命中60000:", token_fee(73000, 2000, 60000))
    print("费用持平命中token:", (D("0.162") - D("0.0961")) * 1000000 / D("1.6"))
    result = recovery_demo()
    print("恢复:", result)
    assert result["safe_count"] == 1 and result["changed_key_count"] == 2
    assert result["recovered"]["emails"] == 0
    assert token_fee(*totals(ledger)) == D("0.0961")
    print("合并离线核验完成；真实质量、缓存、时延、持久化仍未测")


if __name__ == "__main__":
    main()
