import os
import torch
from torch import nn

torch.manual_seed(0)
D, R, ALPHA = 512, 8, 16        # 演示用 512 维；真实 7B 底座同理，r 常取 8/16/32

class LoRA(nn.Module):
    """y = W·x + (x·A·B)·(alpha/r)：W 冻结不动，只训练 A、B 两个小矩阵"""
    def __init__(self, d, r=R, alpha=ALPHA, dropout=0.05):
        super().__init__()
        self.W = nn.Linear(d, d, bias=False)
        self.W.weight.requires_grad_(False)         # 冻结原权重
        self.A = nn.Parameter(torch.randn(d, r) * 0.01)
        self.B = nn.Parameter(torch.zeros(r, d))    # B 初始为 0：刚挂上不改变原输出
        self.drop = nn.Dropout(dropout)
        self.scale = alpha / r

    def forward(self, x):
        return self.W(x) + (self.drop(x) @ self.A @ self.B) * self.scale

class ToyBlock(nn.Module):
    """真实项目：只在注意力的 Q、V 投影层插 LoRA，K 和 FFN 不动"""
    def __init__(self, d=D):
        super().__init__()
        self.q_proj, self.k_proj, self.v_proj = LoRA(d), nn.Linear(d, d), LoRA(d)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        for n, p in self.named_parameters():      # 基座全部冻结，只留 LoRA 的 A、B
            if not n.endswith(("A", "B")):
                p.requires_grad_(False)

    def forward(self, x):
        return x + self.v_proj(self.q_proj(x)) + self.ffn(x)

model = nn.Sequential(*[ToyBlock() for _ in range(12)])   # 12 层"底座"
print("输出形状:", model(torch.randn(2, 10, D)).shape)

total = sum(p.numel() for p in model.parameters())
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"trainable params: {trainable:,} || all params: {total:,}")
print(f"可训练占比 {trainable/total:.2%}  ← 基座 99% 以上被冻住")

# 一个 LoRA 任务 = 两个小矩阵（几十 MB），可以按客户/场景热插拔
torch.save({n: p for n, p in model.named_parameters() if p.requires_grad},
           "lora_weights.pt")
print(f"LoRA 权重文件: {os.path.getsize('lora_weights.pt') / 1e6:.2f} MB")
# 全量微调 = 复制整个模型（7B 约 15GB+），训练完才能换
# 基座不动、按需挂载：一套底座 + N 个 LoRA，就是"模型中台"的物理基础
# 真实项目：from peft import LoraConfig, get_peft_model，把 A、B 挂到 Qwen 的 q_proj/v_proj
