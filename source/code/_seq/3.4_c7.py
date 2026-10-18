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


import torch
import torch.nn as nn

class BasicBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        # 尺寸/通道变了才用 1×1 卷积把 x 投影成同形状，否则恒等直连
        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))   # 主路径 F(x)
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)                     # ★ 残差相加：F(x) + x
        return torch.relu(out)

block = BasicBlock(16, 32, stride=2)
y = block(torch.randn(2, 16, 32, 32))
print("输入:", (2, 16, 32, 32), "→ 输出:", tuple(y.shape))   # (2, 32, 16, 16)
print("主路径学的是 F(x)=输出-x，而不是直接学输出——梯度有了直达通道")


img = np.array([[0, 0, 9, 9]] * 4)        # 左半边全黑、右半边全亮 = 一条竖边
kernel = np.array([[-1, 0, 1]] * 3)       # 每一行都是"右减左"
fmap = [[(img[i:i+3, j:j+3] * kernel).sum() for j in range(2)] for i in range(2)]


x = np.array([[1,4,2,5],[3,2,1,0],[6,0,1,3],[2,1,2,0]])
pooled = x.reshape(2, 2, 2, 2).max(axis=(1, 3))   # 每 2×2 一格，取最大


w_x, w_h, h = 1.0, 0.5, 0.0
for t, x_t in enumerate([1, 0, 0], 1):
    h = np.tanh(w_x * x_t + w_h * h)      # 后两步没有新输入，纯靠记忆打折
