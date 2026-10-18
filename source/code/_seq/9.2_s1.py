from types import SimpleNamespace as NS

# 演示客户端：带图就给"看图说话"的答案，不带图只能泛泛而谈（接真实模型换成 OpenAI()）
class DemoClient:
    def __init__(self):
        self.chat = NS(completions=NS(create=self._create))
    def _create(self, **kw):
        content = kw["messages"][0]["content"]
        has_img = any(c.get("type") == "image_url" for c in content)
        text = ("图中 3 号机柜指示灯红灯、网口无灯，疑似电源模块或网线故障，"
                "建议先换电源再查链路。" if has_img
                else "设备异常可能与电源、网络、硬件老化有关，建议现场逐一排查。")
        return NS(choices=[NS(message=NS(content=text))])

client = DemoClient()

def ask(prompt, image_url=None):
    content = [{"type": "text", "text": prompt}]
    if image_url:
        content.append({"type": "image_url",
                        "image_url": {"url": image_url}})   # 图片走同一入口
    r = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": content}],
    )
    return r.choices[0].message.content

q = "这张图里的设备有什么异常？可能是什么故障？"
print("纯文本回答:", ask(q))                 # 只能泛泛而谈
print("图文回答:  ", ask(q, "https://example.com/rack.jpg"))
# 纯文本：通用建议；带图：能指出"3 号指示灯红灯、网口无灯"这种具体证据
# 多模态不是新模型，是把图像编码进同一个 Transformer 的输入序列（见 9.2）
