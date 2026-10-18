# -*- coding: utf-8 -*-
"""c4060_budget.py —— 5-F「拿你的卡算一遍」的示范账：本机 RTX 4060 / 8188 MiB。

口径与 4.4（KV Cache）、4.14（权重字节数）一致；每个数都能用这文件复算。
"""
import subprocess

# ── 0. 先读出这张卡的显存（真跑，不写死）────────────────────────────
out = subprocess.run(
    ['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'],
    capture_output=True, text=True, encoding='utf-8').stdout.strip()
name, mem = [x.strip() for x in out.split(',')]
mib = int(mem.split()[0])
GIB = 1024 ** 3
total = mib * 1024 ** 2
print(f'【0】本机显卡：{name}｜显存 {mib} MiB = {total / GIB:.3f} GiB')

# ── 1. 显存要先扣掉"住人"的开销 ─────────────────────────────
OVERHEAD_GIB = 1.5        # CUDA context + 驱动 + 桌面占用，本机实测量级
budget = total - OVERHEAD_GIB * GIB
print(f'\n【1】能拿来放模型的预算：{total / GIB:.2f} GiB − 开销 {OVERHEAD_GIB} GiB '
      f'≈ {budget / GIB:.2f} GiB')
print('    开销不是常数：跑起来后 `nvidia-smi` 看 "Memory-Usage" 那一列，减一下就是真开销')

# ── 2. 权重占多少：N × 每个参数几个字节 ─────────────────────────
print(f'\n【2】权重体积 = 参数量 × 每参数字节数（FP16=2 / INT8=1 / INT4=0.5）')
print(f"{'参数量':>8}{'FP16':>10}{'INT8':>10}{'INT4':>10}{'装得下吗(FP16/INT8/INT4)':>26}")
for n in (1.5e9, 3e9, 7e9, 14e9):
    sizes = [n * b / GIB for b in (2, 1, 0.5)]
    fit = '  '.join('√' if s <= budget / GIB else '×' for s in sizes)
    print(f'{n / 1e9:>7.1f}B' + ''.join(f'{s:>9.2f}G' for s in sizes) + f'{fit:>24}')

# ── 3. KV Cache：每 token 一份，随上下文线性涨（4.4 口径）──────────
L, KVH, HD, BYTES = 32, 8, 128, 2       # 32 层、8 个 KV 头（GQA）、头维 128、FP16
per_tok = L * 2 * KVH * HD * BYTES
print(f'\n【3】KV Cache = 层数 × 2(K,V) × KV头数 × 头维 × 字节数')
print(f'    每 token：{L} × 2 × {KVH} × {HD} × {BYTES} = {per_tok:,} 字节 '
      f'= {per_tok / 1024:.0f} KiB')
print(f"{'上下文':>8}{'KV Cache':>12}{'占预算比':>10}")
for ctx in (512, 1024, 4096, 16384, 65536):
    kv = ctx * per_tok
    print(f'{ctx:>8,}{kv / GIB:>10.2f} GiB{kv / budget * 100:>9.1f}%')

# ── 4. 合起来：装不装得下 = 权重 + KV + 临时激活 ───────────────────
print(f'\n【4】一次问答占多少：权重 + KV(按上下文) + 临时激活(约 0.5 GiB)')
for n, b, label in ((7e9, 0.5, '7B INT4'), (7e9, 1, '7B INT8'), (3e9, 2, '3B FP16')):
    for ctx in (1024, 8192):
        w = n * b / GIB
        kv = ctx * per_tok / GIB
        act = 0.5
        tot = w + kv + act
        print(f'  {label:<8} 上下文 {ctx:>6,}：权重 {w:5.2f} + KV {kv:5.2f} + 激活 {act:.1f} '
              f'= {tot:5.2f} GiB  {"装得下" if tot <= budget / GIB else "装不下"}')

print('\n【照实说】这是一份**量级估算，不是报价单**：开销 1.5 GiB 是本机经验值，')
print('  不同驱动/桌面环境会差；临时激活按 0.5 GiB 估，长序列会更大。')
print('  真要定配置，用 13.2 的口径自己重算，别照抄这份数。')
