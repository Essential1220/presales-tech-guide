# GQA + 量化的瘦身账（1024 token 的 KV cache）
base = 1024 * 32 * 2 * 8 * 64 * 2        # 32 层 × 2(K/V) × 8 头 × 64 维 × FP16
print(f"全头 FP16 : {base/1024/1024:.0f} MiB")
print(f"GQA 4 组  : {base/2/1024/1024:.0f} MiB（K/V 从 8 份减到 4 份）")
print(f"+ INT8    : {base/2/2/1024/1024:.0f} MiB（数值 2 字节压到 1 字节，共 1/4）")
