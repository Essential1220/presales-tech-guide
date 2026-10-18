import json
from types import SimpleNamespace as NS

# ① 声明工具：告诉模型有哪些函数、参数是什么（JSON Schema）
tools = [{
    "type": "function",
    "function": {
        "name": "query_order",
        "description": "查询订单物流状态",
        "parameters": {
            "type": "object",
            "properties": {"order_id": {"type": "string", "description": "订单号"}},
            "required": ["order_id"],
        },
    },
}]

# 演示客户端：第一轮返回"调用意图"（tool_calls），第二轮组织自然语言（接真实模型换成 OpenAI()）
class DemoClient:
    def __init__(self):
        self.calls = 0
        self.chat = NS(completions=NS(create=self._create))
    def _create(self, **kw):
        self.calls += 1
        if self.calls == 1:
            call = NS(id="call_1", function=NS(
                name="query_order", arguments='{"order_id": "A12345"}'))
            return NS(choices=[NS(message=NS(content=None, tool_calls=[call]))])
        return NS(choices=[NS(message=NS(
            content="订单 A12345 已发货，顺丰 SF1234567，预计明天送达。", tool_calls=None))])

client = DemoClient()
messages = [{"role": "user", "content": "帮我查一下订单 A12345 到哪了"}]

# ② 模型输出"调用意图"（JSON），并不真正执行
resp = client.chat.completions.create(
    model="gpt-4o-mini", messages=messages, tools=tools)
msg = resp.choices[0].message

if msg.tool_calls:                                      # ③ 你的代码接管执行
    call = msg.tool_calls[0]
    args = json.loads(call.function.arguments)           # {"order_id": "A12345"}
    print("模型请求调用:", call.function.name, "参数:", args)
    result = "已发货，顺丰 SF1234567，预计明天送达"         # ④ 查真实系统

    messages += [msg, {"role": "tool",                   # ⑤ 结果回传给模型
                       "tool_call_id": call.id,
                       "content": result}]
    final = client.chat.completions.create(              # ⑥ 模型组织成自然语言
        model="gpt-4o-mini", messages=messages)
    print(final.choices[0].message.content)
# 模型只负责"翻译"：自然语言 ↔ JSON。查数据库、发工单这些脏活累活永远是你的代码在干
