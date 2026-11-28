import math

import torch
from torch.optim import lr_scheduler


def trace(make_scheduler, steps, base_lr=0.1):
    w = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([w], lr=base_lr)
    sched = make_scheduler(opt)
    lrs = []
    for _ in range(steps):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    lrs.append(opt.param_groups[0]["lr"])
    return lrs


def warmup_cosine(t, peak=0.1, warmup=10, total=100):
    if t < warmup:
        return peak * (t + 1) / warmup
    return 0.5 * peak * (1 + math.cos(math.pi * (t - warmup) / (total - warmup)))


SCHEDULES = {
    "step": (lambda o: lr_scheduler.StepLR(o, step_size=30, gamma=0.1), 100),
    "multistep": (lambda o: lr_scheduler.MultiStepLR(o, milestones=[30, 80], gamma=0.1), 100),
    "exponential": (lambda o: lr_scheduler.ExponentialLR(o, gamma=0.95), 100),
    "cosine": (lambda o: lr_scheduler.CosineAnnealingLR(o, T_max=100, eta_min=0), 100),
    "restarts": (lambda o: lr_scheduler.CosineAnnealingWarmRestarts(o, T_0=10, T_mult=2), 70),
}


def main():
    for name, (make, steps) in SCHEDULES.items():
        lrs = trace(make, steps)
        picks = {t: round(lrs[t], 6) for t in (0, 5, 9, 10, 25, 29, 30, 50, 59, 60, 69, 70, 75, 79, 80, 90, 100) if t < len(lrs)}
        print(name, picks)
    print("warmup+cosine", {t: round(warmup_cosine(t), 6) for t in (0, 4, 9, 10, 55, 99)})


if __name__ == "__main__":
    main()
