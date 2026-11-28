# 4.13 固定分数 softmax 玩具：不是实际模型或大海捞针评测
import math

# 一个位置分数为 s，其余 n-1 个位置为 0；扩池时保持分数不变。
print('① 固定分数假设下，一个位置的 softmax 权重')
ns = (2_000, 8_000, 32_000, 128_000)
print(f"{'优势 s \\ 窗口 n':>14}" + ''.join(f'{n // 1000:>9,}K' for n in ns))
for s in (2.0, 4.0, 6.0, 8.0, 12.0):
    print(f"{s:>14.1f}" + ''.join(f'{(math.exp(s) / (math.exp(s) + n - 1)) * 100:>9.2f}%'
                                  for n in ns))
print('  → s=4、n=32000 时为 0.170%；不是句子权重或回答正确率。')
print('    改变真实输入会改变打分，不能据此推断某种措辞的效果。')

print('\n② 保持分数不变，把 128000 个位置的竞争池缩成 16000 个位置')
total, k, s = 128_000, 8, 4.0
w_one = math.exp(s) / (math.exp(s) + total - 1)
w_seg = math.exp(s) / (math.exp(s) + total / k - 1)
print(f"  大池单点权重 {w_one * 100:.3f}%")
print(f"  小池单点权重 {w_seg * 100:.2f}%（比值 {w_seg / w_one:.2f}）")
print('  未模拟分段抽取与汇总；真实流程还需计入额外指令、输出和汇总成本。')

print('\n③ 固定总位置数，把一个普通位置替换成第二个高分位置')
n = 32_000
s = 4.0
one = math.exp(s) / (math.exp(s) + n - 1)
two = 2 * math.exp(s) / (2 * math.exp(s) + n - 2)
print(f"  一个高分位置：权重 {one * 100:.3f}%")
print(f"  两个高分位置合计：{two * 100:.3f}%（{two / one:.2f} 倍）")
print('  真实重复会改变长度、状态与打分；这个比值不是重复提示的质量收益。')

print('\n④ dense 全序列配对数与 KV 载荷的量级（固定其余结构）')
print(f"{'窗口':>9}{'配对数 n²':>14}{'相对 8K':>10}{'KV 载荷相对':>14}")
base = 8_000
for n_ in (8_000, 32_000, 128_000, 1_000_000):
    print(f"{n_ // 1000:>7,}K{n_ * n_:>14.0e}{(n_ / base) ** 2:>10.0f}x{n_ / base:>13.0f}x")
print('  因果掩码影响常数；配对比值不是端到端耗时或账单比值。')
print('  有 KV 的单步 decode 对历史的注意力计算按长度线性增长。')
