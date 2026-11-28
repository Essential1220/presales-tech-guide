# -*- coding: utf-8 -*-
"""复现 3.6 批抖动代码，并演示真实参数更新时 warmup 的学习率变化。"""
import numpy as np, torch

print('=== 正文那段批抖动代码逐字复跑（seed=0）===')
np.random.seed(0)
per_sample = np.random.randn(100_000) + 1.0
for B in (4, 16, 64, 256):
    est = [per_sample[np.random.randint(0, len(per_sample), B)].mean() for _ in range(2000)]
    print(f"B={B:3d}  批梯度的抖动(标准差)={np.std(est):.3f}")

print('\n=== 同一份代码，把 .mean() 改成 .sum()（忘求平均）===')
np.random.seed(0)
per_sample = np.random.randn(100_000) + 1.0
for B in (4, 16, 64, 256):
    est = [per_sample[np.random.randint(0, len(per_sample), B)].sum() for _ in range(2000)]
    print(f"B={B:3d}  抖动(标准差)={np.std(est):.3f}")

print('\n=== warmup：实际更新参数后调用 sched.step()，观察学习率递增 ===')
parameter = torch.zeros(1, requires_grad=True)
opt = torch.optim.Adam([parameter], lr=0.1)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100))
print('  构造 scheduler 之后、一次 step 都没调时，param_groups 里的 lr =', opt.param_groups[0]['lr'])
for i in range(1, 4):
    opt.zero_grad()
    loss = (parameter - 1).square().mean()
    loss.backward()
    opt.step()
    sched.step()
    print(f'  第 {i} 次 sched.step() 之后 lr = {opt.param_groups[0]["lr"]}')
print('  torch 版本:', torch.__version__)
