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
print('CPU/NumPy 单次矩阵乘计时，不是实际 prefill/decode 基准；没有 KV 或自回归依赖。')
print(f"整块矩阵乘（1024×512）: {t_pre*1000:.1f} ms")
print(f"重复单行矩阵乘（1024 次）: {t_dec*1000:.1f} ms；时间比 {t_dec/t_pre:.2f}")
