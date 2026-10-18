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
