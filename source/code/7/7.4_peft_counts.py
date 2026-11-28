"""Illustrative PEFT parameter counts and deterministic adapter merging."""
import torch
from torch.nn import functional as F


def peft_counts(d_model=4096, virtual_tokens=16, layers=32, bottleneck=64, rank=8):
    """Counts under explicit teaching assumptions, not a particular model."""
    prompt = virtual_tokens * d_model
    prefix_one_layer = 2 * virtual_tokens * d_model  # one K prefix and one V prefix
    adapter_one = 2 * d_model * bottleneck + d_model + bottleneck
    return {
        "prompt_tuning": prompt,
        "prefix_one_layer": prefix_one_layer,
        "prefix_all_layers": layers * prefix_one_layer,
        "adapter_one": adapter_one,
        "adapter_all_layers": layers * adapter_one,
        "lora_one_square_matrix": 2 * d_model * rank,
    }


def projection_manifest(d_model=4096, d_ff=11008, layers=32, kv_dim=None):
    """Explicit independent projections; shape order is (input, output), not tensor storage."""
    kv_dim = d_model if kv_dim is None else kv_dim
    if any(type(x) is not int or x <= 0 for x in (d_model, d_ff, layers, kv_dim)):
        raise ValueError("dimensions and layer count must be positive integers")
    shapes = {
        "q_proj": (d_model, d_model), "k_proj": (d_model, kv_dim),
        "v_proj": (d_model, kv_dim), "o_proj": (d_model, d_model),
        "gate_proj": (d_model, d_ff), "up_proj": (d_model, d_ff),
        "down_proj": (d_ff, d_model),
    }
    return {f"layers.{layer}.{name}": shape
            for layer in range(layers) for name, shape in shapes.items()}


def target_parameter_count(manifest, targets, rank=8):
    """Audit a shape manifest, NOT PEFT target_modules matching or actual module injection."""
    if type(rank) is not int or rank <= 0:
        raise ValueError("rank must be a positive integer")
    if not targets or len(set(targets)) != len(targets):
        raise ValueError("targets must be nonempty and unique")
    selected = {name: shape for name, shape in manifest.items()
                if name.rsplit(".", 1)[-1] in targets}
    missing = set(targets) - {name.rsplit(".", 1)[-1] for name in selected}
    if missing:
        raise ValueError(f"target projections not found: {sorted(missing)}")
    if any(len(shape) != 2 or any(type(x) is not int or x <= 0 for x in shape)
           for shape in selected.values()):
        raise ValueError("each selected projection needs positive input/output dimensions")
    return {"modules": sorted(selected),
            "parameters": sum(rank * sum(shape) for shape in selected.values())}


def injection_example():
    manifest = projection_manifest()
    ranges = {
        "qv": ("q_proj", "v_proj"),
        "attention": ("q_proj", "k_proj", "v_proj", "o_proj"),
        "all_block_linear": ("q_proj", "k_proj", "v_proj", "o_proj",
                             "gate_proj", "up_proj", "down_proj"),
    }
    return {name: target_parameter_count(manifest, targets) for name, targets in ranges.items()}


def merge_two_adapters():
    """W_merged = W + s1 B1 A1 + s2 B2 A2; compare before changing any live weight."""
    torch.manual_seed(11)
    d_out, d_in, rank = 5, 4, 2
    weight = torch.arange(20, dtype=torch.float64).reshape(d_out, d_in) / 10.0
    a1 = torch.arange(8, dtype=torch.float64).reshape(rank, d_in) / 7.0
    b1 = torch.ones(d_out, rank, dtype=torch.float64) / 3.0
    a2 = torch.arange(8, dtype=torch.float64).reshape(rank, d_in).flip(0) / 9.0
    b2 = torch.ones(d_out, rank, dtype=torch.float64) / 5.0
    x = torch.arange(12, dtype=torch.float64).reshape(3, d_in) / 11.0
    s1, s2 = 2.0, 0.5
    separate = (F.linear(x, weight) + s1 * F.linear(F.linear(x, a1), b1)
                + s2 * F.linear(F.linear(x, a2), b2))
    merged_weight = weight + s1 * (b1 @ a1) + s2 * (b2 @ a2)
    merged = F.linear(x, merged_weight)
    error = (separate - merged).abs().max().item()
    torch.testing.assert_close(separate, merged, rtol=1e-12, atol=1e-12)
    return error


def main():
    counts = peft_counts()
    print("Assumptions: d_model=4096, virtual_tokens=16, layers=32, bottleneck=64, LoRA r=8")
    for name, value in counts.items():
        print(f"{name}: {value:,}")
    print("Prefix count assumes trainable K and V at every layer; implementations differ.")
    print("Adapter count includes down/up projections and their biases; placement differs.")
    for name, selection in injection_example().items():
        print(f"{name}: matched projections={len(selection['modules'])}; "
              f"LoRA parameters={selection['parameters']:,}")
    try:
        target_parameter_count({"layers.0.qkv_proj": (4096, 12288)}, ("q_proj", "v_proj"))
    except ValueError as error:
        print(f"Fused-QKV mismatch rejected: {error}")
    error = merge_two_adapters()
    print(f"two-adapter merge max absolute error={error:.3e}")
    print("This checks algebra only; it does not show that two task adapters should be combined.")


if __name__ == "__main__":
    main()
