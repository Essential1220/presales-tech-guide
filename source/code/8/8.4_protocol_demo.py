"""MCP 接入数量与调用标识的确定性演示。

不启动 Server、不联网。N+M 只表示公共适配层的复用思路，不是代码量定理。
在仓库根目录执行：python source/code/8/8.4_protocol_demo.py
"""

import json

PROTOCOL_VERSION = "2026-07-28"


def adaptation_account(applications, tools):
    """逐应用适配与共享协议适配的数量对比。"""
    if applications < 1 or tools < 1:
        raise ValueError("应用数和工具数都必须至少为 1")
    separate = applications * tools
    shared = applications + tools
    return {
        "应用数": applications,
        "工具数": tools,
        "逐应用适配数": separate,
        "共享协议适配数": shared,
        "减少的适配数": separate - shared,
        "减少比例": round((separate - shared) / separate, 4),
    }


def current_tool_call(order_id="A-100", request_id=7):
    """构造 2026-07-28 的 tools/call 正文；不含 HTTP 头，不执行工具。

    来源：https://raw.githubusercontent.com/modelcontextprotocol/modelcontextprotocol/main/docs/specification/2026-07-28/basic/index.mdx
    """
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "method": "tools/call",
        "params": {
            "name": "lookup_order",
            "arguments": {"order_id": order_id},
            # 官方规范 basic/index.mdx 的 _meta 示例：元数据属于 params。
            "_meta": {
                "io.modelcontextprotocol/protocolVersion": PROTOCOL_VERSION,
                "io.modelcontextprotocol/clientInfo": {"name": "teaching-client", "version": "1.0"},
                "io.modelcontextprotocol/clientCapabilities": {},
            },
        },
    }


def pair_results(calls, results):
    """按模型调用标识配对，不按函数名或返回先后配对。"""
    expected = [call["call_id"] for call in calls]
    if len(expected) != len(set(expected)):
        raise ValueError("模型调用标识不能重复")
    by_id = {}
    for result in results:
        call_id = result.get("call_id")
        if call_id in by_id:
            raise ValueError(f"结果标识重复：{call_id}")
        by_id[call_id] = result
    if set(by_id) != set(expected):
        raise ValueError("结果与调用的标识集合不一致")
    return [by_id[call_id] for call_id in expected]


def main():
    calls = [
        {"call_id": "model-call-a", "name": "lookup_order", "arguments": {"order_id": "A-100"}},
        {"call_id": "model-call-b", "name": "lookup_order", "arguments": {"order_id": "A-200"}},
    ]
    reversed_results = [
        {"call_id": "model-call-b", "status": "success", "result": {"status": "待付款"}},
        {"call_id": "model-call-a", "status": "success", "result": {"status": "已发货"}},
    ]
    output = {
        "适配数量": adaptation_account(3, 10),
        "当前规范工具请求": current_tool_call(),
        "乱序返回后的正确配对": pair_results(calls, reversed_results),
        "三种标识": {
            "模型调用标识": "model-call-a",
            "JSON-RPC 请求标识": 7,
            "业务幂等键": "request-1",
        },
    }
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
