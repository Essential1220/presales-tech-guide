"""最小工具调度器：参数校验、授权、审批、幂等、超时与有限重试。

只使用 Python 标准库和内存中的假数据，不联网、不访问真实业务系统。
validate_arguments 只实现教学所需的 JSON Schema 子集，不是完整实现。
在仓库根目录执行：python source/code/8/8.9_tool_dispatch_demo.py
"""

import copy
import hashlib
import hmac
import json
import math
import re


TOOL_SCHEMAS = {
    "lookup_order": {
        "type": "object",
        "properties": {
            "order_id": {"type": "string", "minLength": 5, "maxLength": 32, "pattern": "^[A-Z]-[0-9]{3}$"}
        },
        "required": ["order_id"],
        "additionalProperties": False,
    },
    "create_ticket": {
        "type": "object",
        "properties": {
            "order_id": {"type": "string", "pattern": "^[A-Z]-[0-9]{3}$"},
            "title": {"type": "string", "minLength": 1, "maxLength": 80},
        },
        "required": ["order_id", "title"],
        "additionalProperties": False,
    },
}
WRITE_TOOLS = {"create_ticket"}
TOKENS = {
    "token-a-read": {"tenant": "tenant-a", "scopes": {"orders:read"}},
    "token-a-write": {"tenant": "tenant-a", "scopes": {"tickets:write"}},
}


class ToolError(Exception):
    def __init__(self, code, message, retryable=False):
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable


def authenticate(token):
    """模拟可信身份层；真实系统必须验证签名、过期、受众和撤销状态。"""
    principal = TOKENS.get(token)
    if principal is None:
        raise ToolError("unauthenticated", "缺少有效身份凭据")
    return {"tenant": principal["tenant"], "scopes": set(principal["scopes"])}


def argument_fingerprint(arguments):
    encoded = json.dumps(arguments, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def make_approval_digest(call, principal):
    """生成绑定租户、工具与参数的审批摘要；教学脚本不把它当数字签名。"""
    payload = {"tenant": principal["tenant"], "tool": call["name"], "arguments": call["arguments"]}
    return argument_fingerprint(payload)


def validate_arguments(value, schema, path="arguments"):
    """验证 object/string/integer/number/boolean 及本示例用到的约束。"""
    errors = []
    expected = schema.get("type")
    type_checks = {
        "object": lambda item: isinstance(item, dict),
        "string": lambda item: isinstance(item, str),
        "integer": lambda item: isinstance(item, int) and not isinstance(item, bool),
        "number": lambda item: isinstance(item, (int, float)) and not isinstance(item, bool),
        "boolean": lambda item: isinstance(item, bool),
        "array": lambda item: isinstance(item, list),
        "null": lambda item: item is None,
    }
    if expected is not None:
        allowed = expected if isinstance(expected, list) else [expected]
        if not any(type_checks[kind](value) for kind in allowed):
            return [f"{path} 类型应为 {' 或 '.join(allowed)}"]

    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path} 不在允许的取值中")
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in value:
                errors.append(f"{path}.{key} 为必填项")
        if schema.get("additionalProperties") is False:
            for key in value:
                if key not in properties:
                    errors.append(f"{path}.{key} 是未声明的参数")
        for key, subschema in properties.items():
            if key in value:
                errors.extend(validate_arguments(value[key], subschema, f"{path}.{key}"))
    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            errors.append(f"{path} 长度不能小于 {schema['minLength']}")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            errors.append(f"{path} 长度不能大于 {schema['maxLength']}")
        if "pattern" in schema and re.search(schema["pattern"], value) is None:
            errors.append(f"{path} 不匹配声明的格式")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path} 不能小于 {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path} 不能大于 {schema['maximum']}")
    return errors


class ToolDispatcher:
    """宿主侧调度器；模型只提交调用意图，不能直接访问后端。"""

    def __init__(self):
        self.orders = {
            "A-100": {"tenant": "tenant-a", "status": "已发货"},
            "A-200": {"tenant": "tenant-a", "status": "待付款"},
            "A-300": {"tenant": "tenant-a", "status": "处理中", "simulated_ms": 50},
            "B-100": {"tenant": "tenant-b", "status": "已取消"},
        }
        self.tickets = {}
        self.attempts = {}
        self.transient_failures = {"A-200": 1}
        self.idempotency = {}
        self.execution_log = []

    @staticmethod
    def _envelope(call, status, **fields):
        return {"call_id": call.get("call_id"), "tool": call.get("name"), "status": status, **fields}

    @staticmethod
    def _error(call, code, message, retryable=False, **fields):
        return ToolDispatcher._envelope(
            call,
            "error",
            executed=False,
            attempts=fields.pop("attempts", 0),
            error={"code": code, "message": message, "retryable": retryable},
            **fields,
        )

    @staticmethod
    def _fingerprint(arguments):
        return argument_fingerprint(arguments)

    def _authorize(self, name, arguments, principal):
        scope = "orders:read" if name == "lookup_order" else "tickets:write"
        if scope not in principal.get("scopes", set()):
            raise ToolError("forbidden", "当前身份没有执行该工具所需的权限")
        order = self.orders.get(arguments["order_id"])
        if order is None:
            raise ToolError("not_found", "未找到订单", retryable=False)
        if order["tenant"] != principal["tenant"]:
            raise ToolError("forbidden", "订单不属于当前租户")

    def _execute(self, name, arguments, principal, timeout_ms):
        key = (name, arguments["order_id"])
        self.attempts[key] = self.attempts.get(key, 0) + 1
        self.execution_log.append({"tool": name, "arguments": copy.deepcopy(arguments), "tenant": principal["tenant"]})
        order_id = arguments["order_id"]
        if self.orders[order_id].get("simulated_ms", 0) > timeout_ms:
            raise ToolError("timeout", "工具执行超时", retryable=True)
        if name == "lookup_order":
            if self.transient_failures.get(order_id, 0):
                self.transient_failures[order_id] -= 1
                raise ToolError("temporary_failure", "服务暂时不可用", retryable=True)
            return {"order_id": order_id, **copy.deepcopy(self.orders[order_id])}
        if name == "create_ticket":
            ticket_id = f"T-{len(self.tickets) + 1}"
            self.tickets[ticket_id] = {"order_id": arguments["order_id"], "title": arguments["title"]}
            return {"ticket_id": ticket_id, "status": "created"}
        raise ToolError("unknown_tool", "工具未注册")

    def dispatch(self, call, principal, approved=False, timeout_ms=20, max_retries=1,
                 approval_digest=None):
        """principal 应来自可信身份层；审批必须绑定本次工具与参数。"""
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            raise ValueError("max_retries 必须是非负整数")
        if (isinstance(timeout_ms, bool) or not isinstance(timeout_ms, (int, float))
                or not math.isfinite(timeout_ms) or timeout_ms <= 0):
            raise ValueError("timeout_ms 必须是有限正数")
        if not isinstance(call, dict):
            return self._error({}, "invalid_call", "调用请求必须是对象")
        if not isinstance(call.get("call_id"), str) or not call["call_id"]:
            return self._error(call, "invalid_call", "调用请求缺少有效标识")
        name = call.get("name")
        if not isinstance(name, str) or not name:
            return self._error(call, "invalid_call", "工具名必须是非空字符串")
        if name not in TOOL_SCHEMAS:
            return self._error(call, "unknown_tool", "工具未注册")
        arguments = call.get("arguments")
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                return self._error(call, "invalid_json", "参数不是合法 JSON")
        errors = validate_arguments(arguments, TOOL_SCHEMAS[name])
        if errors:
            return self._error(call, "invalid_arguments", "；".join(errors))
        arguments = copy.deepcopy(arguments)
        try:
            self._authorize(name, arguments, principal)
        except ToolError as exc:
            return self._error(call, exc.code, exc.message, exc.retryable)

        idempotency_key = None
        fingerprint = None
        if name in WRITE_TOOLS:
            idempotency_key = call.get("idempotency_key")
            if not isinstance(idempotency_key, str) or not idempotency_key:
                return self._error(call, "missing_idempotency_key", "写操作必须提供业务幂等键")
            if not approved:
                return self._envelope(
                    call,
                    "approval_required",
                    executed=False,
                    attempts=0,
                    approval={"tool": name, "arguments": arguments, "effect": "创建工单"},
                )
            expected_digest = make_approval_digest(dict(call, arguments=arguments), principal)
            if not isinstance(approval_digest, str) or not hmac.compare_digest(approval_digest, expected_digest):
                return self._error(call, "approval_invalid", "审批未绑定当前工具与参数")
            fingerprint = self._fingerprint(arguments)
            record_key = (principal["tenant"], name, idempotency_key)
            previous = self.idempotency.get(record_key)
            if previous is not None:
                if previous["fingerprint"] != fingerprint:
                    return self._error(call, "idempotency_conflict", "同一幂等键对应了不同参数")
                return self._envelope(call, "success", executed=False, attempts=0, cached=True,
                                      result=copy.deepcopy(previous["result"]))

        attempts = 0
        while True:
            attempts += 1
            try:
                result = self._execute(name, arguments, principal, timeout_ms)
                if name in WRITE_TOOLS:
                    self.idempotency[(principal["tenant"], name, idempotency_key)] = {
                        "fingerprint": fingerprint,
                        "result": copy.deepcopy(result),
                    }
                return self._envelope(call, "success", executed=True, attempts=attempts, result=result)
            except ToolError as exc:
                can_retry = exc.retryable and name not in WRITE_TOOLS and attempts <= max_retries
                if can_retry:
                    continue
                return self._error(
                    call,
                    exc.code,
                    exc.message,
                    exc.retryable,
                    attempts=attempts,
                    side_effect_unknown=name in WRITE_TOOLS and exc.code == "timeout",
                )

    def dispatch_token(self, call, token, **options):
        """先认证，再做参数、授权与审批检查。"""
        try:
            principal = authenticate(token)
        except ToolError as exc:
            return self._error(call if isinstance(call, dict) else {}, exc.code, exc.message)
        return self.dispatch(call, principal, **options)


def make_dispatcher():
    dispatcher = ToolDispatcher()
    dispatcher.transient_failures["A-200"] = 1
    return dispatcher


def demo_calls(dispatcher, principal):
    write_call = {
        "name": "create_ticket",
        "arguments": {"order_id": "A-100", "title": "核对发票"},
        "idempotency_key": "request-1",
    }
    approval = make_approval_digest(write_call, principal)
    changed_call = dict(write_call, arguments={"order_id": "A-100", "title": "修改后的标题"})
    return [
        dispatcher.dispatch({"call_id": "call-1", "name": "lookup_order", "arguments": {"order_id": "A-100"}}, principal),
        dispatcher.dispatch({"call_id": "call-2", "name": "lookup_order", "arguments": {}}, principal),
        dispatcher.dispatch({"call_id": "call-3", "name": "lookup_order", "arguments": {"order_id": "A-100", "extra": True}}, principal),
        dispatcher.dispatch({"call_id": "call-4", "name": "lookup_order", "arguments": {"order_id": "B-100"}}, principal),
        dispatcher.dispatch({"call_id": "call-5", "name": "lookup_order", "arguments": {"order_id": "A-200"}}, principal),
        dispatcher.dispatch(dict(write_call, call_id="call-6"), principal),
        dispatcher.dispatch(dict(write_call, call_id="call-7"), principal, approved=True, approval_digest=approval),
        dispatcher.dispatch(dict(write_call, call_id="call-8"), principal, approved=True, approval_digest=approval),
        dispatcher.dispatch(
            dict(changed_call, call_id="call-9"),
            principal,
            approved=True,
            approval_digest=make_approval_digest(changed_call, principal),
        ),
        dispatcher.dispatch({"call_id": "call-10", "name": "not_registered", "arguments": {}}, principal),
        dispatcher.dispatch({"call_id": "call-11", "name": "lookup_order", "arguments": {"order_id": "A-300"}}, principal),
    ]


def main():
    dispatcher = make_dispatcher()
    principal = {"tenant": "tenant-a", "scopes": {"orders:read", "tickets:write"}}
    results = demo_calls(dispatcher, principal)

    auth_dispatcher = make_dispatcher()
    write_call = {
        "call_id": "auth-write",
        "name": "create_ticket",
        "arguments": {"order_id": "A-100", "title": "身份与审批演示"},
        "idempotency_key": "auth-request-1",
    }
    write_principal = authenticate("token-a-write")
    auth_results = {
        "缺少凭据": auth_dispatcher.dispatch_token(
            {"call_id": "auth-read", "name": "lookup_order", "arguments": {"order_id": "A-100"}},
            None,
        ),
        "只读身份查询": auth_dispatcher.dispatch_token(
            {"call_id": "auth-read", "name": "lookup_order", "arguments": {"order_id": "A-100"}},
            "token-a-read",
        ),
        "只读身份写操作": auth_dispatcher.dispatch_token(
            write_call, "token-a-read", approved=True,
            approval_digest=make_approval_digest(write_call, write_principal),
        ),
        "审批未绑定参数": auth_dispatcher.dispatch_token(
            write_call, "token-a-write", approved=True,
        ),
        "完整审批": auth_dispatcher.dispatch_token(
            write_call, "token-a-write", approved=True,
            approval_digest=make_approval_digest(write_call, write_principal),
        ),
    }
    print(json.dumps({
        "调用结果": results,
        "工单数": len(dispatcher.tickets),
        "执行日志": dispatcher.execution_log,
        "认证与授权演示": auth_results,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
