n, d = 20, 64
uncached = 2 * d * d * sum(range(1, n + 1))
cached = 2 * d * d * n
kv_bytes = 2 * n * d * 2

print('单层、无输入 prompt，从长度 1 扩展到 20；只数 K 和 V 两次投影。')
print('一次乘加记 1 MAC；若换算 FLOPs，两列均约乘 2。')
print('不缓存 K/V 投影 MAC:', uncached)
print('缓存 K/V 投影 MAC:', cached)
print(f'投影工作量比: {uncached / cached:.1f}，不是完整生成加速比。')
print(f'末步缓存为 2 张 {n}×{d} 表，FP16 载荷 {kv_bytes} 字节。')
print('新 Q 仍需读取历史 K/V；本例未计注意力、MLP、多层与分配开销。')
