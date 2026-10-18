import numpy as np
x, t = 1.0, 0.0                                # 和上一段同样的数据

def forward_loss(w1_here, w2_here, w3_here):
    """给一组权重，返回前向一遍的损失。数值梯度只需要这一个函数，不需要任何求导公式"""
    a1 = max(w1_here * x, 0)
    a2 = max(w2_here * a1, 0)
    return (w3_here * a2 - t) ** 2

epsilon = 1e-4
weights = np.array([2.0, 3.0, -1.0])               # 回到更新前的那组权重
manual = np.array([36.0, 24.0, -72.0])             # 上面链式法则手推的结果
numeric = np.zeros(3)
for i in range(3):                                  # 一个参数一个参数地"推一下看变化"
    up, down = weights.copy(), weights.copy()
    up[i] += epsilon
    down[i] -= epsilon
    numeric[i] = (forward_loss(*up) - forward_loss(*down)) / (2 * epsilon)

print("B 手推梯度:", manual)
print("B 数值梯度:", numeric)
print("B 最大差值:", np.abs(manual - numeric).max())
