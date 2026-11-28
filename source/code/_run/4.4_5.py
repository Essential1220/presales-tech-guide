# TTFT/TPOT 的时长账：总时长 = TTFT + (输出长度 - 1) × TPOT
for prompt, out_len, ttft, tpot in [(1000, 500, 2.0, 0.02), (200, 50, 0.5, 0.02), (8000, 1000, 6.0, 0.02),
                                   (200, 1, 0.5, 0.02)]:
    total = ttft + (out_len - 1) * tpot
    print(f"提示 {prompt} token 生成 {out_len} token → 总时长 {total:.2f}s（首字 {ttft}s + {out_len - 1}×{tpot*1000:.0f}ms）")
