import numpy as np

# RoPE：《春晓》的"不"在位置 3，取 Q 中第 i=2 对维度，原值 (1, 0)
theta = 10000 ** (-2 * 2 / 16)              # 频率 θ₂
alpha = 3 * theta                           # 转角 = 位置 × 频率
x_new, y_new = np.cos(alpha), np.sin(alpha)
print(f"θ₂={theta:.1f}  α={alpha:.1f}  (1, 0) → ({x_new:.2f}, {y_new:.2f})")
print("长度不变:", round(x_new ** 2 + y_new ** 2, 6))
print("权重共享省下:", 3502 * 96, "个参数")
