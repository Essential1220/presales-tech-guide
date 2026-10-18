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
