"""Deterministic optimizer-step arithmetic and early-stop checkpoint selection."""
import copy
import math

import numpy as np
import torch


def optimizer_steps(samples, micro_batch, accumulation, devices):
    if min(samples, micro_batch, accumulation, devices) <= 0:
        raise ValueError("all values must be positive")
    effective_batch = micro_batch * accumulation * devices
    return effective_batch, math.ceil(samples / effective_batch)


def select_checkpoint(metrics, patience=2, min_delta=0.0, mode="min"):
    """Strict improvement; patience counts validation events, not epochs or updates."""
    metrics = list(metrics)
    if (not metrics or not all(math.isfinite(value) for value in metrics)
            or type(patience) is not int or patience <= 0
            or not math.isfinite(min_delta) or min_delta < 0 or mode not in ("min", "max")):
        raise ValueError("invalid metrics or early-stop configuration")
    best, stale, stopped = 0, 0, len(metrics) - 1
    for index in range(1, len(metrics)):
        gain = metrics[best] - metrics[index] if mode == "min" else metrics[index] - metrics[best]
        if gain > min_delta:
            best, stale = index, 0
        else:
            stale += 1
        if stale >= patience:
            stopped = index
            break
    return {"best_event": best + 1, "stopped_event": stopped + 1,
            "best_metric": metrics[best], "stale": stale}


def checkpoint_resume_example():
    """Four tiny scalar updates; compare complete in-memory state with weights-only restore."""
    def create(value=0.0):
        parameter = torch.tensor(value, dtype=torch.float64, requires_grad=True)
        optimizer = torch.optim.AdamW(
            [parameter], lr=0.1, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01,
        )
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.8)
        return parameter, optimizer, scheduler

    def update(state, targets):
        parameter, optimizer, scheduler = state
        for target in targets:
            optimizer.zero_grad(set_to_none=True)
            (parameter - target).square().backward()
            optimizer.step()
            scheduler.step()

    targets = (1.0, -0.5, 2.0, -1.0)
    continuous = create()
    update(continuous, targets)
    interrupted = create()
    update(interrupted, targets[:2])
    checkpoint = copy.deepcopy({
        "weight": interrupted[0].detach(), "optimizer": interrupted[1].state_dict(),
        "scheduler": interrupted[2].state_dict(), "next_target": 2,
    })
    resumed = create(checkpoint["weight"].item())
    resumed[1].load_state_dict(checkpoint["optimizer"])
    resumed[2].load_state_dict(checkpoint["scheduler"])
    update(resumed, targets[checkpoint["next_target"]:])
    weights_only = create(checkpoint["weight"].item())
    update(weights_only, targets[checkpoint["next_target"]:])
    torch.testing.assert_close(continuous[0], resumed[0], rtol=0, atol=0)
    return {"continuous": continuous[0].item(), "resumed": resumed[0].item(),
            "weights_only": weights_only[0].item(),
            "resume_abs_error": abs(continuous[0].item() - resumed[0].item()),
            "weights_only_abs_error": abs(continuous[0].item() - weights_only[0].item())}


def early_stop_example():
    """A hand-written validation curve; no model is trained."""
    validation_losses = np.array([0.90, 0.70, 0.60, 0.62, 0.58, 0.61, 0.63], dtype=np.float64)
    weights = np.arange(1, 8, dtype=np.float64)  # stand-ins for checkpoint contents
    patience, min_delta = 2, 0.0
    best_index, stale = 0, 0
    for index in range(1, len(validation_losses)):
        if validation_losses[index] < validation_losses[best_index] - min_delta:
            best_index, stale = index, 0
        else:
            stale += 1
        if stale >= patience:
            return {
                "best_epoch": best_index + 1,
                "stopped_epoch": index + 1,
                "best_loss": float(validation_losses[best_index]),
                "restored_weight": float(weights[best_index]),
                "last_weight": float(weights[-1]),
            }
    return {
        "best_epoch": best_index + 1,
        "stopped_epoch": len(validation_losses),
        "best_loss": float(validation_losses[best_index]),
        "restored_weight": float(weights[best_index]),
        "last_weight": float(weights[-1]),
    }


def main():
    effective, steps = optimizer_steps(1000, 4, 8, 2)
    print(f"effective batch={effective}; steps/epoch=ceil(1000/{effective})={steps}; "
          f"steps for 3 epochs={3 * steps}")
    result = early_stop_example()
    print("validation losses: [0.90, 0.70, 0.60, 0.62, 0.58, 0.61, 0.63]")
    print(f"patience=2: best epoch={result['best_epoch']}, stop epoch={result['stopped_epoch']}, "
          f"best loss={result['best_loss']:.2f}")
    print(f"restored checkpoint marker={result['restored_weight']:g}; "
          f"last checkpoint marker={result['last_weight']:g}")
    selected = select_checkpoint([0.90, 0.70, 0.60, 0.62, 0.58, 0.61, 0.63])
    print(f"Generic selector: best event={selected['best_event']}; "
          f"stop event={selected['stopped_event']}")
    state = checkpoint_resume_example()
    print(f"Scalar AdamW: continuous={state['continuous']:.12f}; "
          f"resumed={state['resumed']:.12f}; weights-only={state['weights_only']:.12f}")
    print(f"Complete-state resume absolute error={state['resume_abs_error']:.3e}; "
          f"weights-only error={state['weights_only_abs_error']:.6f}")
    print("The loss curve and checkpoint markers are constructed teaching data, not experimental results.")


if __name__ == "__main__":
    main()
