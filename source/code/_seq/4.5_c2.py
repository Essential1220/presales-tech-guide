# 三种架构的参数/FLOPs 怎么算
d, L, dff, V = 768, 12, 3072, 32000   # BERT-base 量级

attn = 4 * d * d + 4 * d             # Q/K/V/O 投影 + 偏置
ffn  = 2 * d * dff + dff + d         # 两层 + 偏置
emb  = V * d * 2                     # 输入+输出词向量表（共享/不共享取 ×2 保守）
per_layer = attn + ffn

print(f"每层: 注意力 {attn/1e6:.1f}M + FFN {ffn/1e6:.1f}M = {per_layer/1e6:.1f}M")
print(f"Encoder-only (BERT):  {emb/1e6:.0f}M + {L}×{per_layer/1e6:.1f}M = {(emb + L*per_layer)/1e6:.0f}M")
print(f"Decoder-only (GPT):   {emb/1e6:.0f}M + {L}×{per_layer/1e6:.1f}M = {(emb + L*per_layer)/1e6:.0f}M（带因果掩码）")
print(f"Encoder-Decoder(T5):  {emb/1e6:.0f}M + {2*L}×{per_layer/1e6:.1f}M = {(emb + 2*L*per_layer)/1e6:.0f}M（双倍层）")

# 每 token 生成 FLOPs（decode，近似 2×参数量）
for name, params in [('Decoder-only', emb + L*per_layer), ('Enc-Dec', emb + 2*L*per_layer)]:
    print(f"{name} 生成 1 token ≈ 2×{params/1e6:.0f}M = {2*params/1e9:.2f} GFLOP")


import numpy as np

def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()

# 一句话 4 个词，每个词一个 3 维向量（真实模型维度是 512/768）
X = np.array([[1.0, 0.0, 0.5],    # 猫
              [0.9, 0.1, 0.4],    # 追
              [0.0, 1.0, 0.2],    # 蝴蝶
              [0.1, 0.9, 0.3]])   # ，

Wq = np.eye(3)                    # 示意用：Q/K/V 由三个可学习矩阵产出
Wk = np.eye(3)
Wv = np.eye(3)

Q, K, V = X @ Wq, X @ Wk, X @ Wv

scores = Q @ K.T / np.sqrt(3)     # ① 每个词对所有词的相似度，÷√d 防数值爆炸
weights = np.array([softmax(row) for row in scores])   # ② 变成注意力权重
out = weights @ V                 # ③ 按权重把全句信息揉进每个词

print("注意力权重（第 0 个词看谁）:", weights[0].round(2))
print("输出向量[0]:", out[0].round(2), "← 已融合全句信息")
# 多头注意力 = 并行做几组 Q/K/V，从语法、语义、指代等不同角度看关系
