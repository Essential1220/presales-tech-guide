# -*- coding: utf-8 -*-
"""3.14 RoPE 实测：正文那 9 行 + "点积只看相对距离"的三行证明 + 两个常见写错。"""
import numpy as np, math, io, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

theta = 10000 ** (-2 * 2 / 16)
alpha = 3 * theta
x_new, y_new = np.cos(alpha), np.sin(alpha)
print(f"θ₂={theta:.1f}  α={alpha:.1f}  (1, 0) → ({x_new:.2f}, {y_new:.2f})")
print("长度不变:", round(x_new ** 2 + y_new ** 2, 6))
print("权重共享省下:", 3502 * 96, "个参数")
print(f"   精确值 ({x_new:.4f}, {y_new:.4f})｜位置 30 的转角 = {30*theta:.1f} rad = {math.degrees(30*theta):.1f}°")

print('\n=== 各对维度的频率（快慢刻度）===')
for i in (0, 1, 2, 7):
    th = 10000 ** (-2 * i / 16)
    print(f'   第 {i} 对：θ={th:.4f}｜位置 3 转 {3*th:.4f} rad｜位置 30 转 {30*th:.4f} rad｜差 {27*th:.4f}')
print('   漏掉负号后：', [round(float(10000 ** (2 * i / 16)), 4) for i in (0, 1, 2, 7)])


def rot(v, ang):
    c, s = math.cos(ang), math.sin(ang)
    return np.array([v[0] * c - v[1] * s, v[0] * s + v[1] * c])


print('\n=== 证明"点积只看相对距离"（距离都是 2 的三组位置）===')
q, k = np.array([1.0, 0.5]), np.array([-0.3, 1.2])
th = 10000 ** (-4 / 16)
for a, b in [(3, 1), (30, 28), (100, 98)]:
    print(f'   位置({a},{b}) 旋转后点积 = {float(rot(q, a*th) @ rot(k, b*th)):.6f}｜不旋转 = {float(q@k):.6f}')

print('\n=== 只取 cos 的错法（原值 (1, 0.5)）===')
v = np.array([1.0, 0.5])
print(f'   错法 x·cos α = {v[0]*math.cos(alpha):.4f}｜正法 x cos α − y sin α = {rot(v, alpha)[0]:.4f}'
      f'（第二项 {v[1]*math.sin(alpha):.4f} 被漏掉）')
