import numpy as np
# 纯幂律: L(C) = 3.2 * C^(-0.05)（省去不可约损失项，聚焦可学习部分）
C = np.array([1e17, 1e18, 1e19, 1e20])
L = 3.2 * C ** (-0.05)

k, b = np.polyfit(np.log(C[:3]), np.log(L[:3]), 1)   # 前 3 点做 log-log 线性拟合
pred = np.exp(k * np.log(C[3]) + b)
print(f"拟合: L ≈ {np.exp(b):.2f} · C^({k:.4f})   （真指数 -0.05）")
print(f"外推 C=1e20: 预测 {pred:.4f} | 真值 {L[3]:.4f} | 相对误差 {abs(pred-L[3])/L[3]*100:.2f}%")

half_mult = 2 ** (1 / abs(k))
print(f"损失减半 → 计算量 × 2^(1/|k|) = 2^{1/abs(k):.1f} ≈ {half_mult:.0f} 倍")
print(f"验算: 计算量翻 {half_mult:.0f} 倍后损失 = {3.2*(C[3]*half_mult)**(-0.05):.4f} ≈ 原损失 {L[3]:.4f} 的一半")
