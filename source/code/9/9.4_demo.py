#!/usr/bin/env python3
"""用确定性的资源账、调度模拟和前缀匹配解释推理效率。

全部计算都在 CPU 上完成，不加载模型，不访问网络，也不冒充 GPU 实测。
"""
from __future__ import annotations

import argparse
import math
import sys


DEFAULT_PARAMETERS = 7264
DEFAULT_LAYERS = 2
DEFAULT_WIDTH = 16
DEFAULT_HEADS = 2


def roofline_account(
    parameters: int,
    batch_size: int,
    bytes_per_weight: float,
    peak_flops: float,
    bandwidth_bytes_per_second: float,
) -> dict[str, float]:
    """把一次 decode 简化成读权重加批量矩阵乘，只算理论下界。"""
    if parameters <= 0 or batch_size <= 0 or bytes_per_weight <= 0:
        raise ValueError("参数量、批大小和权重字节数必须为正")
    if not all(math.isfinite(value) and value > 0 for value in (peak_flops, bandwidth_bytes_per_second)):
        raise ValueError("峰值算力和带宽必须有限且为正")
    weight_bytes = parameters * bytes_per_weight
    flops = 2 * parameters * batch_size
    arithmetic_intensity = flops / weight_bytes
    machine_balance = peak_flops / bandwidth_bytes_per_second
    memory_seconds = weight_bytes / bandwidth_bytes_per_second
    compute_seconds = flops / peak_flops
    return {
        "weight_bytes": weight_bytes,
        "flops": flops,
        "arithmetic_intensity": arithmetic_intensity,
        "machine_balance": machine_balance,
        "memory_seconds": memory_seconds,
        "compute_seconds": compute_seconds,
        "lower_bound_seconds": max(memory_seconds, compute_seconds),
        "bound": "memory" if memory_seconds >= compute_seconds else "compute",
    }


def kv_cache_bytes(
    layers: int,
    width: int,
    heads: int,
    tokens: int,
    batch_size: int,
    bytes_per_value: int,
    kv_groups: int | None = None,
) -> int:
    """K 与 V 各存一份；kv_groups 用于演示 MQA/GQA 的键值头数。"""
    groups = heads if kv_groups is None else kv_groups
    values = (layers, width, heads, tokens, batch_size, bytes_per_value, groups)
    if any(value <= 0 for value in values) or groups > heads or width % heads:
        raise ValueError("KV 维度必须为正，键值头不能超过查询头，宽度必须能被头数整除")
    head_width = width // heads
    return 2 * layers * batch_size * tokens * groups * head_width * bytes_per_value


def static_batch_stats(lengths: list[int], slots: int) -> dict[str, int | float]:
    """静态批次按最长请求等待，整组完成后才处理下一组。"""
    if slots <= 0 or not lengths or any(length <= 0 for length in lengths):
        raise ValueError("请求长度与槽位数必须为正")
    elapsed = 0
    active_slot_steps = 0
    for start in range(0, len(lengths), slots):
        group = lengths[start : start + slots]
        duration = max(group)
        elapsed += duration
        active_slot_steps += sum(group)
    capacity = elapsed * slots
    return {
        "makespan": elapsed,
        "active_slot_steps": active_slot_steps,
        "idle_slot_steps": capacity - active_slot_steps,
        "slot_utilization": active_slot_steps / capacity,
    }


def continuous_batch_makespan(lengths: list[int], slots: int) -> int:
    """所有请求在 0 时刻排队，每个 decode 迭代重新填补空槽。"""
    if slots <= 0 or not lengths or any(length <= 0 for length in lengths):
        raise ValueError("请求长度与槽位数必须为正")
    waiting = list(lengths)
    active: list[int] = []
    elapsed = 0
    while waiting or active:
        while waiting and len(active) < slots:
            active.append(waiting.pop(0))
        if not active:
            break
        elapsed += 1
        active = [remaining - 1 for remaining in active if remaining > 1]
    return elapsed


def common_prefix_length(first: list[int], second: list[int]) -> int:
    count = 0
    for left, right in zip(first, second):
        if left != right:
            break
        count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parameters", type=int, default=DEFAULT_PARAMETERS)
    parser.add_argument("--peak-flops", type=float, default=1e12)
    parser.add_argument("--bandwidth", type=float, default=1e12)
    args = parser.parse_args()

    print(f"python={sys.version.split()[0]} device=cpu mode=theoretical_account peak_flops={args.peak_flops:.0f} bandwidth_bytes_per_second={args.bandwidth:.0f}")
    for batch_size in (1, 16):
        result = roofline_account(
            args.parameters, batch_size, 4.0, args.peak_flops, args.bandwidth
        )
        print(
            f"roofline_fp32 batch={batch_size} weight_bytes={result['weight_bytes']:.0f} "
            f"flops={result['flops']:.0f} arithmetic_intensity={result['arithmetic_intensity']:.6f} "
            f"machine_balance={result['machine_balance']:.6f} memory_ms={result['memory_seconds'] * 1e3:.6f} "
            f"compute_ms={result['compute_seconds'] * 1e3:.6f} lower_bound_ms={result['lower_bound_seconds'] * 1e3:.6f} "
            f"bound={result['bound']}"
        )

    int4 = roofline_account(args.parameters, 1, 0.5, args.peak_flops, args.bandwidth)
    fp32 = roofline_account(args.parameters, 1, 4.0, args.peak_flops, args.bandwidth)
    print(
        f"quantization: fp32_weight_bytes={fp32['weight_bytes']:.0f} int4_weight_bytes={int4['weight_bytes']:.0f} "
        f"ideal_memory_ratio={fp32['weight_bytes'] / int4['weight_bytes']:.6f} storage_only=True excludes_quantization_metadata=True kernel_benchmark=False"
    )

    tiny_kv = kv_cache_bytes(DEFAULT_LAYERS, DEFAULT_WIDTH, DEFAULT_HEADS, 1024, 1, 4)
    hypothetical_kv = kv_cache_bytes(32, 4096, 32, 4096, 1, 2)
    print(
        f"kv_cache: tiny_layers={DEFAULT_LAYERS} width={DEFAULT_WIDTH} heads={DEFAULT_HEADS} fp32_bytes_per_token={tiny_kv // 1024} "
        f"tokens=1024 bytes={tiny_kv} KiB={tiny_kv / 1024:.0f}"
    )
    print(
        f"kv_cache_hypothetical: layers=32 width=4096 heads=32 fp16_bytes_per_token={hypothetical_kv // 4096} "
        f"tokens=4096 bytes={hypothetical_kv} GiB={hypothetical_kv / 2**30:.6f} batch=1 not_a_benchmark=True"
    )

    lengths = [2, 8, 3, 4, 5]
    static = static_batch_stats(lengths, 3)
    continuous = continuous_batch_makespan(lengths, 3)
    print(
        f"scheduling: lengths={lengths} slots=3 static_makespan={static['makespan']} "
        f"static_active_slot_steps={static['active_slot_steps']} static_idle_slot_steps={static['idle_slot_steps']} "
        f"static_utilization={static['slot_utilization']:.6f} continuous_makespan={continuous} "
        f"saved_iterations={static['makespan'] - continuous} all_requests_waiting_at_zero=True"
    )

    cached_prefix = [1, 2, 3, 4, 5]
    previous_prefix = [1, 2, 3, 4, 9]
    shared = common_prefix_length(cached_prefix, previous_prefix)
    print(
        f"prefix_cache: cached={previous_prefix} request={cached_prefix} shared_tokens={shared} "
        f"prefill_tokens_before={len(cached_prefix)} prefill_tokens_after={len(cached_prefix) - shared} "
        f"saved_fraction={shared / len(cached_prefix):.6f} decode_weight_reads_saved=0"
    )


if __name__ == "__main__":
    main()
