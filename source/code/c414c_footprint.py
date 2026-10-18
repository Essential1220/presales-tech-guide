# 4.14 量化的工程账：装不装得下、快多少、什么时候不该省
import math

BW = 2.0e12        # 单卡显存带宽 2 TB/s（A100 量级，演示口径）


def bytes_per_param(prec):
    return {'FP32': 4, 'FP16/BF16': 2, 'INT8': 1, 'INT4': 0.5, 'INT2': 0.25}[prec]


print('① 权重体积与单卡可行性（权重 + 少量开销，不含 KV Cache）')
print(f"{'精度':<11}{'7B 权重':>10}{'14B':>9}{'32B':>9}{'70B':>10}{'能塞进 24G 卡吗(7B/14B/32B/70B)':>34}")
for prec in ('FP32', 'FP16/BF16', 'INT8', 'INT4', 'INT2'):
    b = bytes_per_param(prec)
    sizes = {N: N * 1e9 * b / 1024 ** 3 for N in (7, 14, 32, 70)}
    ok = ''.join('√ ' if v <= 24 else '× ' for v in sizes.values())
    print(f"{prec:<11}" + ''.join(f'{v:>10.1f}G' if i == 0 else f'{v:>9.1f}G'
                                  for i, v in enumerate(sizes.values())) + f'{ok:>28}')

print('\n② 每生成一个 token 要把权重读一遍（4.4 的带宽账），所以体积≈速度')
print(f"{'精度':<11}{'7B 每token 读':>14}{'单流上限':>12}{'70B 每token 读':>15}{'单流上限':>12}")
for prec in ('FP16/BF16', 'INT8', 'INT4'):
    b = bytes_per_param(prec)
    w7 = 7e9 * b
    w70 = 70e9 * b
    t7, t70 = w7 / BW * 1000, w70 / BW * 1000
    print(f"{prec:<11}{w7 / 1024**3:>12.1f}G{1000 / t7:>10.0f}t/s"
          f"{w70 / 1024**3:>13.1f}G{1000 / t70:>10.0f}t/s")
print('  → 从 FP16 到 INT4，权重量化直接把 decode 的单流吞吐上限抬 4 倍——')
print('    因为它少搬了 4 倍的数据，而 decode 卡的本来就是搬数据（算术强度极低）。')

print('\n③ 但省的不是白省的：量化档位与代价')
rows = [
    ('FP16 基线', '精度无损', '体积最大，70B 需要多卡', '通用起点'),
    ('INT8 权重量化', '几乎无损', '需要量化工具链与校准', '生产常用'),
    ('INT4（AWQ/GPTQ）', '常见 1–3 个点的任务分下降', '需要校准集；代码/数学类更易掉', '显存紧张、并发要求高'),
    ('W4A16 / GGUF 档', '随 K-quants 档位波动大', 'CPU/端侧推理性能一般', '端侧、个人设备'),
    ('INT4 + 激活也 4bit', '掉点明显，需 QAT 或更好算法', '工程复杂', '一般不建议直接上'),
]
print(f"  {'方案':<20}{'精度代价':<24}{'其他代价':<26}{'适用'}")
for a, b_, c, e in rows:
    print(f"  {a:<20}{b_:<24}{c:<26}{e}")

print('\n④ 一个常被忽略的量：KV Cache 也要量化，而且它随上下文涨')
for ctx in (4096, 32768, 131072):
    kv_fp16 = ctx * 32 * 2 * 8 * 128 * 2          # 32 层、8 KV 头、128 维、K/V 各一份、2 字节
    print(f"  上下文 {ctx // 1024:>3}K：FP16 KV {kv_fp16 / 1024**3:>6.2f} G"
          f" → INT8 {kv_fp16 / 1024**3 / 2:>6.2f} G"
          f" → INT4 {kv_fp16 / 1024**3 / 4:>6.2f} G")
print('  → 7B 模型 FP16 权重约 13 G。128K 上下文的 KV 比权重还大，')
print('    所以“权重量化”只解决一半问题，长上下文的另一半在 KV 上（4.4 的 GQA 同理）。')
