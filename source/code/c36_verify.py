# -*- coding: utf-8 -*-
"""精确复现 3.6 正文两段：批抖动（逐字照抄正文代码）与 warmup 漏 sched.step() 的真实学习率。"""
import numpy as np, torch
from torch import nn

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

print('\n=== warmup：LambdaLR 构造后不调 sched.step()，学习率被冻在几？===')
opt = torch.optim.Adam([torch.zeros(1, requires_grad=True)], lr=0.1)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100))
print('  构造 scheduler 之后、一次 step 都没调时，param_groups 里的 lr =', opt.param_groups[0]['lr'])
for i in range(1, 4):
    sched.step()
    print(f'  第 {i} 次 sched.step() 之后 lr = {opt.param_groups[0]["lr"]}')
print('  torch 版本:', torch.__version__)
