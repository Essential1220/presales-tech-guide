 # 演示客户端：模仿 OpenAI SDK 接口、按脚本返回预置回复——无 API Key 也能跑通对比
# 接真实模型：client = OpenAI()，其余代码一字不改
from types import SimpleNamespace as NS
class DemoClient:
    def __init__(self, script):
        self.script = list(script)
        self.chat = NS(completions=NS(create=lambda **kw: NS(
            choices=[NS(message=NS(content=self.script.pop(0)))])))

client = DemoClient([
    # A：任务模糊、没角色、没约束 → 模型只能给空话
    "我们的智能客服系统非常领先，深度赋能行业数字化转型，值得信赖。",
    # B：角色 + 受众 + 结构 + 约束 → 每个字都有信息量
    "7x24 自动应答不间断，多轮对话准确理解诉求，无缝对接工单系统闭环处理，"
    "让客服响应从分钟级压到秒级。",
])

def ask(prompt):
    r = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
    )
    return r.choices[0].message.content

topic = "为智能客服系统写一段 50 字产品介绍"

# 提示词 A：差——任务模糊、没角色、没约束
a = ask(f"{topic}")

# 提示词 B：好——角色 + 受众 + 结构 + 约束
b = ask(f"""你是一位资深 B2B 产品经理。{topic}
受众：金融行业技术总监。
要求：突出 7x24 自动应答、多轮理解、工单系统集成三点；
语气专业但不冰冷；不要出现"领先""赋能"等空话。""")

print("=== 提示词 A ===\n", a)
print("=== 提示词 B ===\n", b)
# 调用参数完全一致，唯一的变量是提示词——差距不是 10%，是能用/不能用
