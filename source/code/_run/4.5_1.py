d, L, dff, V = 768, 12, 3072, 32000

attn = 4 * d * d + 4 * d
ffn = 2 * d * dff + dff + d
emb = V * d
single = emb + L * (attn + ffn)
dual = emb + L * (attn + ffn) + L * (2 * attn + ffn)

print('教学配置：标准多头投影带 bias，源/目标嵌入与词表输出共享一张表。')
print('不计归一化、位置参数与额外任务头；不复现 BERT/T5 型号。')
print(f'注意力投影参数: {attn}；双矩阵 FFN 参数: {ffn}')
print(f'共享词表参数: {emb}')
print(f'单塔参数: {single}（编码器与因果解码器的掩码不增加权重）')
print(f'双塔参数（含交叉注意力）: {dual}')
print(f'单塔不共享输出表时: {single + V * d}')

projection_flops = 2 * L * (4 * d * d + 2 * d * dff) + 2 * d * V
print('\n有 KV 的单位置因果解码，乘加计 2 FLOPs，忽略 bias/归一化/激活/softmax：')
print(f'层内投影/FFN与词表输出: {projection_flops / 1e9:.6f} GFLOP/步')
for t in (1, 1024):
    attention_flops = 4 * L * t * d
    print(f't={t}: 注意力 {attention_flops / 1e9:.6f} GFLOP/步；合计 {(projection_flops + attention_flops) / 1e9:.6f}')
print('双塔的源端编码与交叉 K/V 投影只在请求开始计算；每步另计解码与源文注意力。')
print('以上是结构算术，不是完整 FLOPs 或实测耗时。')
