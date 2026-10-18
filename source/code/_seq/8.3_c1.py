import re
from types import SimpleNamespace as NS

tools = {
    "search_knowledge": lambda q: f"知识库命中：{q} 相关制度 3 条",
    "create_ticket":    lambda q: "工单 TK-1024 创建成功",
}

SYSTEM = """你是运维助理。每一轮先 Thought（想）再 Action（调工具）再 Observation（看结果）。
拿不到信息就继续调工具，拿到就给 Final Answer。格式：
Thought: ...
Action: 工具名(参数)
或 Final Answer: ..."""

# 演示客户端：按脚本输出 Thought/Action 格式的回复（接真实模型换成 OpenAI() 即可）
class DemoClient:
    def __init__(self, script):
        self.script = list(script)
        self.chat = NS(completions=NS(create=lambda **kw: NS(
            choices=[NS(message=NS(content=self.script.pop(0)))])))

client = DemoClient([
    "Thought: 用户问机房断电处理，先查知识库里的预案。\nAction: search_knowledge(机房断电处理)",
    "Thought: 拿到预案了，可以给最终答案。\nFinal Answer: 先切备用电源稳住业务，再按预案排查回路并恢复，详见知识库 3 条制度。",
])

def parse_action(reply):
    m = re.search(r"Action:\s*(\w+)\(([^)]*)\)", reply)     # 解析 Action: 工具名(参数)
    return m.group(1), m.group(2)

def react_loop(question, max_steps=5):
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": question}]
    for step in range(max_steps):                       # ★ 循环 = Agent 的心跳
        reply = client.chat.completions.create(
            model="gpt-4o-mini", messages=messages).choices[0].message.content
        print(f"-- step {step + 1} --\n{reply}")
        if "Final Answer" in reply:                     # 自己判断任务完成
            return reply
        # 解析出工具名和参数 → 执行 → 把结果塞回对话
        tool, arg = parse_action(reply)                 # 如 search_knowledge(机房断电)
        obs = tools[tool](arg)
        messages += [{"role": "assistant", "content": reply},
                     {"role": "user", "content": f"Observation: {obs}"}]
    return "达到最大步数，任务中止"

print(react_loop("机房断电了怎么处理"))
# 普通 LLM 调用：一问一答；Agent：自己决定下一步干什么、什么时候停
