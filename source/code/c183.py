from types import SimpleNamespace as NS

# 演示客户端：摘要调用返回预置文本（接真实模型换成 OpenAI()）
class DemoClient:
    def __init__(self, script):
        self.script = list(script)
        self.chat = NS(completions=NS(create=lambda **kw: NS(
            choices=[NS(message=NS(content=self.script.pop(0)))])))

client = DemoClient([
    "此前对话讨论了部署方案：结论是先做 POC 验证准确率，待办是下周搭测试环境并冻结题库。",
])

MAX_KEEP = 6                      # 最近 N 轮保留原文

def compress(history):
    """历史超过阈值就滚动摘要：老的压缩、新的保留原文"""
    if len(history) <= MAX_KEEP * 2:
        return history
    old, new = history[:-MAX_KEEP * 2], history[-MAX_KEEP * 2:]
    summary = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user",
                   "content": "用 200 字概括以下对话的关键信息、结论和待办：\n"
                              + str(old)}],
    ).choices[0].message.content
    # 摘要置顶 + 原文保留最近几轮：关键信息不丢，成本封顶
    return [{"role": "system", "content": "此前对话摘要：" + summary}] + new

def cost_naive(steps, base_tokens=500, per_step=300):
    """不压缩：第 n 步要把前 n 步全带上，成本 ∑n ≈ n²"""
    return sum(base_tokens + per_step * i for i in range(1, steps + 1))

def cost_compressed(steps, summary_tokens=250):
    """压缩后：摘要固定 + 最近几轮，成本 ≈ 线性"""
    return steps * (summary_tokens + 600)      # 摘要 250 + 最近 6 轮约 600

print("20 步不压缩:", cost_naive(20), "Token")
print("20 步摘要式:", cost_compressed(20), "Token")

history = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"第 {i} 条消息"}
           for i in range(20)]
comp = compress(history)
print(f"历史 {len(history)} 条 → 滚动摘要后 {len(comp)} 条，开头:",
      comp[0]["content"][:30], "...")
# 其他配套手段：重要信息写入外部记忆（长期记忆）、检索式召回（按需取）
# ReAct 每步全量带历史 → 二次方；摘要/记忆/检索 → 压回线性
