import math

T = 128        # 已生成长度（上下文）
D = 64         # 每个词的向量维度

# ── 不用 KV Cache：生成第 T+1 个字时，把前缀全部重算一遍 ──
waste = 0
for step in range(1, 21):              # 生成 20 个新字
    waste += step * D * D              # 每步都重算 step 个位置的 K、V
print("不缓存的重复计算量:", waste)

# ── 用 KV Cache：历史位置的 K/V 存起来，只算新字的 K/V ──
cached = 20 * D * D                    # 20 步只算 20 次增量
print("有缓存的计算量:   ", cached)
print(f"省下的计算 ≈ {waste / cached:.1f} 倍，代价是显存里多存一张 {T}×{D} 的 K/V 表")

# 结论一目了然：长上下文场景 KV Cache 是刚需
# 代价：显存占用随上下文长度线性增长 → 上下文窗口不是越大越免费
# 4.3 的 mini-GPT 生成循环注释里特意写"没有 KV Cache"，就是留给你做这个对照实验的
