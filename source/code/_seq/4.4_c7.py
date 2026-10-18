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


import numpy as np, time
rng = np.random.default_rng(0)
d = 256

def kv_work(n, cached):
    """生成 n 个 token 时 K/V 投影的总计算量；cached=True 只算新 token"""
    W1, W2 = rng.standard_normal((d, d)), rng.standard_normal((d, d))
    ops = 0
    t0 = time.perf_counter()
    for t in range(1, n + 1):
        if cached:
            X = rng.standard_normal((1, d))          # 只有新 token 进网络
        else:
            X = rng.standard_normal((t, d))          # 前 t 个 token 全部重算
        X @ W1; X @ W2                                # K 投影、V 投影
        ops += 2 * X.shape[0] * d * d
    return time.perf_counter() - t0, ops

print(f"{'生成长度':>8} {'不缓存(秒)':>10} {'KV缓存(秒)':>10} {'加速比':>7} {'重算量比':>9}")
for n in (256, 512, 1024):
    t1, ops1 = kv_work(n, cached=False)
    t2, ops2 = kv_work(n, cached=True)
    print(f"{n:>8} {t1:>10.3f} {t2:>10.3f} {t1/t2:>6.1f}x {ops1/ops2:>8.0f}x")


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


# roofline 账：decode 一步的算术强度 vs GPU 的算力带宽比
n, layers, heads, d = 1024, 32, 8, 64
kv = n * layers * 2 * heads * d * 2          # KV cache 字节数（FP16）
flops = 2 * 2 * n * d * heads * layers       # 注意力打分+加权的 FLOPs
print(f"roofline: {flops/1e6:.0f} MFLOP 配 {kv/1024/1024:.0f} MiB 搬运 = {flops/kv:.0f} FLOP/字节")
print(f"A100: 312 TFLOPS ÷ 2 TB/s = {312e12/2e12:.0f} FLOP/字节（差 {312e12/2e12/(flops/kv):.0f} 倍）")
print(f"7B FP16 = 14 GB 权重 → 每 token 读一遍 {14/2000*1000:.0f} ms → 单流上限 ≈ {1000/(14/2000*1000):.0f} tokens/s")


# TTFT/TPOT 的时长账：总时长 = TTFT + 输出长度 × TPOT
for prompt, out_len, ttft, tpot in [(1000, 500, 2.0, 0.02), (200, 50, 0.5, 0.02), (8000, 1000, 6.0, 0.02)]:
    total = ttft + out_len * tpot
    print(f"提示 {prompt} token 生成 {out_len} token → 总时长 {total:.1f}s（首字 {ttft}s + {out_len}×{tpot*1000:.0f}ms）")


import math
# 静态批处理 vs 连续批处理：8 个请求、4 个并发槽
out_lens = [50, 300, 80, 20, 120, 400, 60, 90]
B = 4
useful = sum(out_lens)

makespan_static = slot_steps = 0                    # 静态：同批等最长的
for i in range(0, len(out_lens), B):
    batch = out_lens[i:i+B]
    makespan_static += max(batch)
    slot_steps += max(batch) * len(batch)
print(f"静态批处理: 总耗时 {makespan_static} 步 | 槽位利用率 {useful/slot_steps:.0%}")

free = [0]*B                                       # 连续：谁空谁接
for L in out_lens:
    k = free.index(min(free))
    free[k] += L
makespan_cont = max(free)
print(f"连续批处理: 总耗时 {makespan_cont} 步 | 槽位利用率 {useful/(makespan_cont*B):.0%} | 提速 {makespan_static/makespan_cont:.2f} 倍")

max_len = 2048                                     # PagedAttention 的显存账
reserved = max_len * len(out_lens)
paged = sum(math.ceil(L/16)*16 for L in out_lens)
print(f"预留整段: 占 {reserved} 槽位用 {useful} → 利用率 {useful/reserved:.0%}")
print(f"按页分配(16/页): 占 {paged} 槽位 → 利用率 {useful/paged:.0%}")


# GQA + 量化的瘦身账（1024 token 的 KV cache）
base = 1024 * 32 * 2 * 8 * 64 * 2        # 32 层 × 2(K/V) × 8 头 × 64 维 × FP16
print(f"全头 FP16 : {base/1024/1024:.0f} MiB")
print(f"GQA 4 组  : {base/4/1024/1024:.0f} MiB（K/V 从 8 份减到 4 份）")
print(f"+ INT8    : {base/4/2/1024/1024:.0f} MiB（数值 2 字节压到 1 字节，共 1/8）")
