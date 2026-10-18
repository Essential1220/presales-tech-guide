scores = q @ k.T / math.sqrt(q.shape[-1])       # 相似度打分，÷√d 防数值爆炸
weights = torch.softmax(scores, dim=-1)          # 每行归一化成"注意力权重"
return weights @ v                               # 按权重把 V 汇总成新向量


import math, torch
from torch import nn

D, HEADS, D_FF = 32, 2, 64        # 袖珍配置：词向量 32 维、2 个头

def attention(q, k, v, causal=False):
    scores = q @ k.T / math.sqrt(q.shape[-1])       # 相似度，÷√d 防数值爆炸
    if causal:                                       # 生成任务屏蔽"未来"位置
        mask = torch.triu(torch.ones_like(scores, dtype=torch.bool), 1)
        scores = scores.masked_fill(mask, float("-inf"))
    weights = torch.softmax(scores, dim=-1)          # 变成注意力权重
    return weights @ v                               # 按权重汇总 V

class AttentionHead(nn.Module):
    def __init__(self):
        super().__init__()
        dh = D // HEADS                              # 每头 32/2 = 16 维
        self.q = nn.Linear(D, dh)                    # Q/K/V 三个可学习投影
        self.k = nn.Linear(D, dh)
        self.v = nn.Linear(D, dh)
    def forward(self, x, causal=False):
        return attention(self.q(x), self.k(x), self.v(x), causal)

class MultiHeadAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.heads = nn.ModuleList([AttentionHead() for _ in range(HEADS)])
        self.out = nn.Linear(D, D)                   # 拼接后融合各头信息
    def forward(self, x, causal=False):
        joined = torch.cat([h(x, causal) for h in self.heads], dim=-1)
        return self.out(joined)

class TransformerBlock(nn.Module):                   # 一层 = 注意力 + FFN + 两条残差
    def __init__(self):
        super().__init__()
        self.attn = MultiHeadAttention()
        self.ffn = nn.Sequential(nn.Linear(D, D_FF), nn.ReLU(), nn.Linear(D_FF, D))
        self.n1, self.n2 = nn.LayerNorm(D), nn.LayerNorm(D)
    def forward(self, x):
        x = self.n1(x + self.attn(x))                # 残差连接 + 归一化
        x = self.n2(x + self.ffn(x))
        return x

x = torch.randn(6, D)                                # 一句话 6 个词
print("输入:", tuple(x.shape), "→ 输出:", tuple(TransformerBlock()(x).shape))
# Encoder = N 个块直堆；Decoder 只多一个 causal 掩码 + 对 Encoder 的交叉注意力
# GPT = 堆 Decoder（causal=True）；BERT = 堆 Encoder——同源不同向（见 4.5）


out = torch.relu(self.bn1(self.conv1(x)))   # 主路径 F(x)：卷积→归一化→弯折
out = self.bn2(self.conv2(out))
out += self.shortcut(x)                     # ★ 就这一行：F(x) + x
return torch.relu(out)
