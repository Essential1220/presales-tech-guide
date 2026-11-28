# -*- coding: utf-8 -*-
"""4.14 教学算例：浮点格式、整数量化、MSE、通道粒度与 7B 权重内存。"""
import math


FORMATS = (
    ("FP32", 32, 8, 23),
    ("FP16", 16, 5, 10),
    ("BF16", 16, 8, 7),
)


def _check_bits(bits):
    if isinstance(bits, bool) or not isinstance(bits, int) or not 2 <= bits <= 32:
        raise ValueError("bits 必须是 2 到 32 的整数")


def symmetric_quantize(values, bits, qmin=None, qmax=None):
    """默认使用窄对称码域 [-Q,Q]；返回整数码、scale、零点和重构值。"""
    _check_bits(bits)
    values = list(values)
    if not values:
        raise ValueError("values 不能为空")
    qmax = 2 ** (bits - 1) - 1 if qmax is None else qmax
    qmin = -qmax if qmin is None else qmin
    if qmin >= 0 or qmax <= 0:
        raise ValueError("对称码域必须同时包含负数和正数")
    max_abs = max(abs(value) for value in values)
    scale = max_abs / qmax if max_abs else 1.0
    codes = [max(qmin, min(qmax, round(value / scale))) for value in values]
    return codes, scale, 0, [code * scale for code in codes]


def asymmetric_quantize(values, bits, qmin=None, qmax=None):
    """无符号非对称量化；区间纳入零，零点和整数码均受合法范围约束。"""
    _check_bits(bits)
    values = list(values)
    if not values:
        raise ValueError("values 不能为空")
    qmin = 0 if qmin is None else qmin
    qmax = 2 ** bits - 1 if qmax is None else qmax
    if qmin != 0 or qmax <= 0:
        raise ValueError("本例要求无符号码域从 0 开始")
    low, high = min(min(values), 0.0), max(max(values), 0.0)
    scale = (high - low) / qmax if high > low else 1.0
    zero = max(qmin, min(qmax, round(-low / scale)))
    codes = [max(qmin, min(qmax, round(value / scale) + zero)) for value in values]
    reconstructed = [(code - zero) * scale for code in codes]
    return codes, scale, zero, reconstructed


def mse(original, reconstructed):
    if len(original) != len(reconstructed) or not original:
        raise ValueError("两个序列必须非空且长度一致")
    return sum((left - right) ** 2 for left, right in zip(original, reconstructed)) / len(original)


def relative_rmse(original, reconstructed):
    denominator = math.sqrt(sum(value ** 2 for value in original) / len(original))
    if denominator == 0:
        raise ValueError("原值不能全为零")
    return math.sqrt(mse(original, reconstructed)) / denominator


def quantize_rows(rows, bits, per_channel):
    """逐张量共享一个 scale；逐通道时每一行独立求 scale。"""
    if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("rows 必须是非空矩形")
    if not per_channel:
        flat = [value for row in rows for value in row]
        _, scale, _, _ = symmetric_quantize(flat, bits)
        qmax = 2 ** (bits - 1) - 1
        decoded = []
        for row in rows:
            codes = [max(-qmax, min(qmax, round(value / scale))) for value in row]
            decoded.append([code * scale for code in codes])
        return decoded
    return [symmetric_quantize(row, bits)[3] for row in rows]


def weight_memory_rows(parameters=7_000_000_000):
    specs = (("FP32", 32), ("FP16", 16), ("BF16", 16), ("INT8", 8), ("INT4（理想打包）", 4))
    rows = []
    for name, bits in specs:
        payload = (parameters * bits + 7) // 8
        rows.append((name, payload, payload / 1e9, payload / 2 ** 30))
    return rows


def grouped_int4_memory(parameters=7_000_000_000, group_size=128, metadata_bytes=2):
    if parameters <= 0 or group_size <= 0 or metadata_bytes < 0:
        raise ValueError("参数量、组大小和元数据字节数必须合法")
    # 理想连续打包也必须占用完整字节；不模拟逐行或硬件对齐。
    payload = (parameters + 1) // 2
    groups = (parameters + group_size - 1) // group_size
    metadata = groups * metadata_bytes
    total = payload + metadata
    return payload, groups, metadata, total, total / 1e9, total / 2 ** 30


def main():
    print("【浮点格式：总位数=符号+指数位+尾数位】")
    for name, bits, exponent, mantissa in FORMATS:
        print(f"{name}: {bits}=1+{exponent}+{mantissa}")
    print("FP16 与 BF16 都是 16 bit，但指数和尾数分配不同；INT8/INT4 是整数格式。")

    print("\n【对称与非对称 4 bit】")
    values = [-1.2, -0.4, 0.0, 0.5, 1.8]
    sym_codes, sym_scale, _, sym_decoded = symmetric_quantize(values, 4)
    asym_codes, asym_scale, zero, asym_decoded = asymmetric_quantize(values, 4)
    print(f"原值={values}")
    print(f"对称窄码域 -7..7：scale={sym_scale:.6f}，码={sym_codes}，重构={[round(v, 6) for v in sym_decoded]}")
    print(f"对称 MSE={mse(values, sym_decoded):.6f}，相对 RMSE={relative_rmse(values, sym_decoded):.2%}")
    print(f"非对称码域 0..15：scale={asym_scale:.6f}，整数零点={zero}")
    print(f"非对称码={asym_codes}，重构={[round(v, 6) for v in asym_decoded]}")
    print(f"非对称 MSE={mse(values, asym_decoded):.6f}，相对 RMSE={relative_rmse(values, asym_decoded):.2%}")

    print("\n【整张张量与逐通道】")
    rows = [[0.1, -0.2, 0.3, 0.4, -0.1, 0.2], [0.1, -0.2, 0.3, 0.4, 8.0, 0.2]]
    flat = [value for row in rows for value in row]
    tensor_decoded = quantize_rows(rows, 4, False)
    channel_decoded = quantize_rows(rows, 4, True)
    tensor_flat = [value for row in tensor_decoded for value in row]
    channel_flat = [value for row in channel_decoded for value in row]
    print(f"逐张量 scale={max(abs(v) for v in flat) / 7:.6f}，MSE={mse(flat, tensor_flat):.6f}")
    print(f"逐通道 scale={[round(max(abs(v) for v in row) / 7, 6) for row in rows]}，MSE={mse(flat, channel_flat):.6f}")
    print("通道粒度更细只说明这个离群值算例的误差更小，不保证所有任务都更好。")

    print("\n【7B 裸权重】GB=10^9 bytes，GiB=2^30 bytes")
    print("格式 | payload bytes | GB | GiB")
    for name, payload, gb, gib in weight_memory_rows():
        print(f"{name} | {payload:,} | {gb:.3f} | {gib:.3f}")
    payload, groups, metadata, total, gb, gib = grouped_int4_memory()
    print("INT4 对称分组示例：group_size=128，每组 1 个 FP16 scale，共 2 bytes；零点固定为 0，不另存")
    print(f"权重 payload={payload / 1e9:.3f} GB；{groups:,} 组元数据={metadata:,} bytes={metadata / 1e9:.6f} GB")
    print(f"合计={total:,} bytes={gb:.6f} GB={gib:.6f} GiB")
    asym_total = grouped_int4_memory(metadata_bytes=3)[3]
    print(f"若每组另存 1 个 INT8 零点，元数据为 3 bytes/组，合计={asym_total:,} bytes")
    print("以上假设全部 7B 权重同位宽，已包括该口径内的 embedding；不含 KV、激活、工作区和运行时。")
    print("权重压到 INT4 不会自动把激活或 KV cache 变成 INT4，也不保证端到端延迟降到四分之一。")


if __name__ == "__main__":
    main()
