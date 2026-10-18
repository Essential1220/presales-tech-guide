text = "白日依山尽"
pairs = [(text[:i], text[i]) for i in range(1, len(text))]
for q, a in pairs:
    print(f"看到「{q}」→ 该猜「{a}」")
print("一句 5 个字的话，白送", len(pairs), "道训练题")

# ResNet-50 共 25,557,032 个参数，最后的输出头是 2048→1000 类
backbone = 25_557_032 - (2048 * 1000 + 1000)
head_2cls = 2048 * 2 + 2
print(f"冻结骨干 {backbone:,} 个参数，只训练输出头 {head_2cls:,} 个")
print(f"要学的参数只占全部的 {head_2cls / (backbone + head_2cls):.4%}")


import torch
from torch import nn

D, NUM_LAYERS, MAX_LEN = 32, 2, 32     # 袖珍版；真实 GPT 是 768 维 × 96 层

class CausalSelfAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(D, D * 3)              # 一次投影出 Q/K/V
        self.out = nn.Linear(D, D)
    def forward(self, x):
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        T = x.shape[1]
        scores = q @ k.transpose(-2, -1) / D ** 0.5
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
        scores = scores.masked_fill(mask, float("-inf"))   # 只能看前面的字
        return self.out(torch.softmax(scores, dim=-1) @ v)

class GPTBlock(nn.Module):                           # Pre-Norm：先归一化再进子层
    def __init__(self):
        super().__init__()
        self.attn, self.ffn = CausalSelfAttention(), nn.Sequential(
            nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))
        self.n1, self.n2 = nn.LayerNorm(D), nn.LayerNorm(D)
    def forward(self, x):
        x = x + self.attn(self.n1(x))                # 残差：梯度直达通道
        x = x + self.ffn(self.n2(x))
        return x

class MiniGPT(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.emb = nn.Embedding(vocab, D)            # 字 → 向量
        self.pos = nn.Parameter(torch.zeros(1, MAX_LEN, D))   # 位置信息
        self.blocks = nn.Sequential(*[GPTBlock() for _ in range(NUM_LAYERS)])
        self.head = nn.Linear(D, vocab)              # 输出头：下一个字的打分
    def forward(self, ids):
        x = self.emb(ids) + self.pos[:, :ids.shape[1]]
        return self.head(self.blocks(x))             # [B, T, 词表] 每位置的下字 logits

model = MiniGPT(vocab=1500)                          # 1500 个汉字的词表
print("参数量:", sum(p.numel() for p in model.parameters()))
# 训练循环与 3.3 完全相同（zero_grad→backward→step），目标：预测下一个字

@torch.no_grad()
def generate_poem(model, prompt="", temperature=0.8, top_k=20):
    ids, out = [0] + [ord(c) % 1500 for c in prompt], list(prompt)   # 示意编码
    marks = {5: "，", 11: "。", 17: "，", 23: "。"}   # 五言绝句格律：固定标点位
    while len(out) < 24:
        if len(out) in marks:
            out.append(marks[len(out)])              # 标点走格律规则，不劳驾模型
        else:
            logits = model(torch.tensor([ids]))[0, -1]
            vals, idxs = torch.topk(logits / temperature, top_k)
            nid = idxs[torch.multinomial(torch.softmax(vals, -1), 1)].item()
            ids.append(nid)
            out.append(chr(0x4E00 + nid % 0x2000))   # 示意解码
    return "".join(out)

print(generate_poem(model, prompt="白日"))
# 现代三件套换上去就是 GPT-4 级架构的方向：RoPE 旋转位置编码、
# RMSNorm 归一化、SwiGLU 激活——对照 mini_gpt_modern.ipynb 看差异


import numpy as np

# RoPE：《春晓》的"不"在位置 3，取 Q 中第 i=2 对维度，原值 (1, 0)
theta = 10000 ** (-2 * 2 / 16)              # 频率 θ₂
alpha = 3 * theta                           # 转角 = 位置 × 频率
x_new, y_new = np.cos(alpha), np.sin(alpha)
print(f"θ₂={theta:.1f}  α={alpha:.1f}  (1, 0) → ({x_new:.2f}, {y_new:.2f})")
print("长度不变:", round(x_new ** 2 + y_new ** 2, 6))
print("权重共享省下:", 3502 * 96, "个参数")
