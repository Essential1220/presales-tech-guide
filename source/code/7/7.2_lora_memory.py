"""Deterministic LoRA arithmetic and a tiny CPU matrix check; no model downloads."""
import math

import torch
from torch.nn import functional as F


def lora_parameter_count(d_in, d_out, rank):
    if min(d_in, d_out) <= 0 or rank <= 0:
        raise ValueError("dimensions and rank must be positive")
    return rank * (d_in + d_out)


def lora_fraction(d_in, d_out, rank):
    original = d_in * d_out
    return lora_parameter_count(d_in, d_out, rank) / original


def training_state_bytes(parameters, bytes_per_trainable_parameter=16):
    """FP32 master + BF16 weights + BF16 gradients + two FP32 AdamW moments."""
    return parameters * bytes_per_trainable_parameter


def memory_totals(parameter_count=7_000_000_000, adapter_parameters=7_000_000):
    full = training_state_bytes(parameter_count)
    lora = 2 * parameter_count + training_state_bytes(adapter_parameters)
    qlora = 0.5 * parameter_count + training_state_bytes(adapter_parameters)
    return {"full": full, "lora": lora, "qlora_ideal": qlora}


def quantization_scale_bytes(parameter_count, block_size=64, second_block_size=256):
    """Ideal average scale overhead from QLoRA section 3; ignores tail blocks/metadata."""
    if min(parameter_count, block_size, second_block_size) <= 0:
        raise ValueError("counts and block sizes must be positive")
    return {
        "single": parameter_count * 32 / block_size / 8,
        "double": parameter_count * (8 / block_size + 32 / (block_size * second_block_size)) / 8,
    }


def memory_comparison(extra_bytes=0):
    """Explicitly share an illustrative overhead, not a measured peak-memory model."""
    if not math.isfinite(extra_bytes) or extra_bytes < 0:
        raise ValueError("extra overhead must be finite and nonnegative")
    totals = {name: size + extra_bytes for name, size in memory_totals().items()}
    return {
        "totals": totals,
        "full_over_lora": totals["full"] / totals["lora"],
        "full_over_qlora": totals["full"] / totals["qlora_ideal"],
        "lora_over_qlora": totals["lora"] / totals["qlora_ideal"],
    }


def zero_initialization_and_merge():
    """B=0 leaves output unchanged; the first update moves B but not A or W."""
    torch.manual_seed(7)
    weight = (torch.arange(20, dtype=torch.float64).reshape(5, 4) / 10.0).requires_grad_(False)
    a = (torch.arange(8, dtype=torch.float64).reshape(2, 4) / 10.0).requires_grad_(True)
    b = torch.zeros(5, 2, dtype=torch.float64, requires_grad=True)
    x = torch.arange(12, dtype=torch.float64).reshape(3, 4) / 7.0
    target = torch.arange(15, dtype=torch.float64).reshape(3, 5) / 9.0
    alpha, rank = 4.0, 2
    scale = alpha / rank

    initial = F.linear(x, weight) + scale * F.linear(F.linear(x, a), b)
    torch.testing.assert_close(initial, F.linear(x, weight), rtol=0, atol=0)
    optimizer = torch.optim.SGD((a, b), lr=0.01)
    optimizer.zero_grad(set_to_none=True)
    F.mse_loss(initial, target).backward()
    a_grad_nonzero = int(torch.count_nonzero(a.grad).item())
    b_grad_nonzero = int(torch.count_nonzero(b.grad).item())
    if a_grad_nonzero != 0 or b_grad_nonzero == 0 or weight.grad is not None:
        raise AssertionError("unexpected initialization gradients")
    weight_before = weight.detach().clone()
    a_before = a.detach().clone()
    optimizer.step()
    b_after_first = b.detach().clone()
    if (not torch.equal(weight, weight_before) or not torch.equal(a, a_before)
            or torch.equal(b, torch.zeros_like(b))):
        raise AssertionError("unexpected first optimizer step")
    optimizer.zero_grad(set_to_none=True)
    F.mse_loss(F.linear(x, weight) + scale * F.linear(F.linear(x, a), b), target).backward()
    if torch.count_nonzero(a.grad).item() == 0:
        raise AssertionError("A still has no gradient after B was updated")
    optimizer.step()
    if torch.equal(a, a_before) or not torch.equal(weight, weight_before):
        raise AssertionError("second step did not move A while preserving W")

    with torch.no_grad():
        adapted = F.linear(x, weight) + scale * F.linear(F.linear(x, a), b)
        merged = F.linear(x, weight + scale * (b @ a))
        error = (adapted - merged).abs().max().item()
    torch.testing.assert_close(adapted, merged, rtol=1e-12, atol=1e-12)
    return {
        "alpha_over_rank": scale,
        "a_grad_nonzero": a_grad_nonzero,
        "b_grad_nonzero": b_grad_nonzero,
        "a_moved_on_second_step": not torch.equal(a, a_before),
        "merge_max_abs_error": error,
    }


def main():
    d, rank, alpha = 4096, 8, 16
    original = d * d
    adapters = lora_parameter_count(d, d, rank)
    print(f"LoRA square layer: d={d}, r={rank}, alpha={alpha}, alpha/r={alpha / rank:g}")
    print(f"original={original:,}; A={rank * d:,}; B={d * rank:,}; trainable={adapters:,}")
    print(f"trainable/original={100 * lora_fraction(d, d, rank):.6f}%")
    totals = memory_totals()
    print("Memory assumptions: 7B parameters; BF16 frozen base; 16 bytes per trainable parameter")
    print("(4-byte master + 2-byte weight + 2-byte gradient + 4-byte m + 4-byte v)")
    print("Adapter assumption: 7,000,000 parameters = 0.100000% of the base; not a real 7B architecture")
    for name, value in totals.items():
        print(f"{name}: {value:,} bytes = {value / 1e9:.3f} GB (decimal; excludes activations)")
    print(f"full minus LoRA: {totals['full'] - totals['lora']:,} bytes = "
          f"{(totals['full'] - totals['lora']) / 1e9:.3f} GB")
    for overhead in (0, 8_000_000_000):
        comparison = memory_comparison(overhead)
        print(f"Shared illustrative extra overhead={overhead / 1e9:g} GB: "
              f"full/LoRA={comparison['full_over_lora']:.6f}; "
              f"full/ideal QLoRA={comparison['full_over_qlora']:.6f}; "
              f"LoRA/ideal QLoRA={comparison['lora_over_qlora']:.6f}")
    scales = quantization_scale_bytes(7_000_000_000)
    print(f"Ideal scale overhead: single={scales['single'] / 1e9:.9f} GB; "
          f"double={scales['double'] / 1e9:.9f} GB; "
          f"QLoRA plus double scales={(totals['qlora_ideal'] + scales['double']) / 1e9:.9f} GB")
    result = zero_initialization_and_merge()
    print("Tiny matrix check: initial output equals base exactly")
    print(f"first backward nonzero entries: A={result['a_grad_nonzero']}, B={result['b_grad_nonzero']}")
    print(f"A moved on second step: {result['a_moved_on_second_step']}; base W stayed frozen")
    print(f"after two SGD steps, merge max absolute error={result['merge_max_abs_error']:.3e}")
    print("QLoRA ideal base uses 0.5 bytes/parameter and excludes quantization constants and activations.")


if __name__ == "__main__":
    main()
