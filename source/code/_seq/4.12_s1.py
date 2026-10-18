# 4.12 长链为什么难：端到端正确率是每步正确率的连乘
import math
from math import comb


print('① 端到端正确率 ≈ 每步正确率的连乘（演示口径：各步独立）')
print(f"{'步数 n':>8}" + ''.join(f"{'q=%.2f' % q:>10}" for q in (0.80, 0.90, 0.95, 0.98)))
for n in (1, 2, 4, 8, 16, 32):
    print(f"{n:>8}" + ''.join(f'{q ** n:>10.3f}' for q in (0.80, 0.90, 0.95, 0.98)))
