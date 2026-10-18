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
