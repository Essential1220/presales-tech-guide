# roofline 账：decode 一步的算术强度 vs GPU 的算力带宽比
n, layers, heads, d = 1024, 32, 8, 64
kv = n * layers * 2 * heads * d * 2          # KV cache 字节数（FP16）
flops = 2 * 2 * n * d * heads * layers       # 注意力打分+加权的 FLOPs
print(f"roofline: {flops/1e6:.0f} MFLOP 配 {kv/1024/1024:.0f} MiB 搬运 = {flops/kv:.0f} FLOP/字节")
print(f"A100: 312 TFLOPS ÷ 2 TB/s = {312e12/2e12:.0f} FLOP/字节（差 {312e12/2e12/(flops/kv):.0f} 倍）")
print(f"7B FP16 = 14 GB 权重 → 每 token 读一遍 {14/2000*1000:.0f} ms → 单流上限 ≈ {1000/(14/2000*1000):.0f} tokens/s")
