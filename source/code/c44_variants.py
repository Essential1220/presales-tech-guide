# -*- coding: utf-8 -*-
"""4.4 变体实测：KV 显存阶梯、重算比、GQA/量化组合、并发数对连续批处理的影响。"""
import math, io, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

print('=== A KV 显存阶梯（每 token 字节 = 层×2×KV头×头维×2字节）===')
for tag, layers, kvh, hd in (('教学模型 32/8/64', 32, 8, 64), ('结构假设 32/8/128', 32, 8, 128),
                             ('结构假设 80/8/128', 80, 8, 128)):
    per = layers * 2 * kvh * hd * 2
    print(f'   {tag}: 每 token {per:,} 字节 = {per/1024:.0f} KiB｜1K→{per*1024/1024/1024/1024:.2f} GiB｜'
          f'32K→{per*32768/1024/1024/1024:.2f} GiB｜128K→{per*131072/1024/1024/1024:.2f} GiB')
print('   对照权重：8B FP16 = 16 GB、70B FP16 = 140 GB')

print('\n=== B 不缓存的重算比 (n+1)/2 ===')
for n in (20, 128, 256, 1024, 4096):
    print(f'   生成 {n:>5} 个 token：重算比 (1+…+n)/n = {(n + 1) / 2:>8.1f} 倍')

print('\n=== C GQA 与量化的组合账（基线 64 MiB）===')
base = 1024 * 32 * 2 * 8 * 64 * 2
for tag, groups, byte in (('全头 FP16', 8, 2), ('GQA 4 组 FP16', 4, 2), ('MQA 1 组 FP16', 1, 2),
                          ('GQA 4 组 INT8', 4, 1), ('GQA 4 组 4bit', 4, 0.5)):
    v = 1024 * 32 * 2 * groups * 64 * byte
    print(f'   {tag:16}: {v/1024/1024:6.1f} MiB（基线的 1/{base/v:.0f}）')

print('\n=== D 并发槽数 B 对"连续批处理"收益的影响（输出长度固定那 8 个请求）===')
out_lens = [50, 300, 80, 20, 120, 400, 60, 90]
useful = sum(out_lens)
for B in (2, 4, 8):
    st = slot = 0
    for i in range(0, len(out_lens), B):
        b = out_lens[i:i + B]
        st += max(b)
        slot += max(b) * len(b)
    free = [0] * B
    for L in out_lens:
        free[free.index(min(free))] += L
    cont = max(free)
    print(f'   B={B}: 静态 {st} 步（利用率 {useful/slot:.0%}）→ 连续 {cont} 步（利用率 {useful/(cont*B):.0%}）｜提速 {st/cont:.2f}×')

print('\n=== E 页大小对 PagedAttention 利用率的影响（预留 2048 那组）===')
for page in (8, 16, 64, 256):
    paged = sum(math.ceil(L / page) * page for L in out_lens)
    print(f'   每页 {page:>3} 个 token：占 {paged:>6,} 槽位 → 利用率 {useful/paged:.0%}')

print('\n=== F TTFT/TPOT 换个数：Prompt Cache 命中把首字砍掉 80% 之后 ===')
for tag, ttft in (('未命中', 6.0), ('命中（省 80%）', 6.0 * 0.2)):
    total = ttft + (1000 - 1) * 0.02
    print(f'   提示 8000 token、生成 1000 token、TTFT {ttft:.1f}s → 总时长 {total:.2f}s｜'
          f'首字占比 {ttft/total:.0%}')

print('\n=== G 算术强度随 KV 头数怎么变（Q 头固定 8，MQA 把搬运砍到 1/8）===')
n, layers, d, query_heads = 1024, 32, 64, 8
for heads in (8, 4, 1):
    kv = n * layers * 2 * heads * d * 2
    flops = 2 * 2 * n * d * query_heads * layers  # QK + AV，乘加计 2 FLOPs
    print(f'   KV 头 {heads}: 搬运 {kv/1024/1024:5.1f} MiB｜强度 {flops/kv:5.0f} FLOP/字节'
          f'｜QK+AV FLOPs {flops}（FP16 KV 载荷减少，Q 头和计算量不变）')
