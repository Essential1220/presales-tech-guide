import numpy as np, time
# 同样 1024 个 token：prefill 整段并行 vs decode 逐个串行
np.random.seed(0)
n, d = 1024, 512
W = np.random.randn(d, d)

Xb = np.random.randn(n, d)
t0 = time.perf_counter(); _ = Xb @ W; t_pre = time.perf_counter() - t0   # prefill：整段并行

x = np.random.randn(1, d)
t0 = time.perf_counter()
for _ in range(n):
    x @ W                                          # decode：1024 次单 token
t_dec = time.perf_counter() - t0
print(f"Prefill（1024 token 并行一次）: {t_pre*1000:.1f} ms")
print(f"Decode（1024 次单 token 串行）: {t_dec*1000:.1f} ms | 慢 {t_dec/t_pre:.0f} 倍")
