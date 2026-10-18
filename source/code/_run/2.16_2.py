a = (1, 2); b = (3, 4)
low = (a[0] * b[0] + a[1] * b[1]) ** 2   # 低维：先求内积，再平方（多项式核）

# 高维映射 φ(x1, x2) = (x1², √2·x1x2, x2²)，逐坐标相乘再相加
phi_a = (a[0] ** 2, math.sqrt(2) * a[0] * a[1], a[1] ** 2)
phi_b = (b[0] ** 2, math.sqrt(2) * b[0] * b[1], b[1] ** 2)
high = phi_a[0] * phi_b[0] + phi_a[1] * phi_b[1] + phi_a[2] * phi_b[2]

print("低维 (a·b)^2 =", low)
print("高维 φ(a)·φ(b) =", high)
print("两者相等:", abs(low - high) < 1e-9)
