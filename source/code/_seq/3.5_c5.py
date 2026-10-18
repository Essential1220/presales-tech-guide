act1 = max(w1 * x, 0)     # 2.0
act2 = max(w2 * act1, 0)  # 6.0
pred = w3 * act2          # -6.0
loss = (pred - t) ** 2    # 36.0


dloss_dpred = 2 * (pred - t)                       # -12：平方误差对预测
dloss_dw3   = dloss_dpred * act2                   # -72：w3 的输入是 act2
dloss_dact2 = dloss_dpred * w3                     # 往回传给 act2
dloss_dw2   = dloss_dact2 * (1.0 if act2 > 0 else 0.0) * act1   # 穿 ReLU 再乘输入


w1_new = w1 - learning_rate * dloss_dw1   # 2 − 0.1×36 = −1.6  ← 跨过 0 了


import numpy as np

x, t = 1.0, 0.0                      # 输入 1，希望网络输出 0
w1, w2, w3 = 2.0, 3.0, -1.0          # 三个权重，故意给错
learning_rate = 0.1                  # 每一步迈多大

# ── 前向：把每一步的中间值记下来（反向要拿它们算放大倍数，不记就得重算）──
act1 = max(w1 * x, 0)                # ReLU：负数变 0，正数原样通过
act2 = max(w2 * act1, 0)
pred = w3 * act2
loss = (pred - t) ** 2               # 平方误差：离目标越远罚得越重
print("A 前向：act1={:.1f} act2={:.1f} pred={:.1f} loss={:.1f}".format(act1, act2, pred, loss))

# ── 反向：从损失往回，逐层乘放大倍数，每步只用上一层的结果 ──
dloss_dpred = 2 * (pred - t)                       # 平方误差对预测的放大倍数
dloss_dw3 = dloss_dpred * act2                     # w3 直连输出，乘它的输入 act2
dloss_dact2 = dloss_dpred * w3                     # 往回传给 act2，乘 w3
dloss_dw2 = dloss_dact2 * (1.0 if act2 > 0 else 0.0) * act1   # 穿过 ReLU，再乘 w2 的输入 act1
dloss_dact1 = dloss_dact2 * (1.0 if act2 > 0 else 0.0) * w2
dloss_dw1 = dloss_dact1 * (1.0 if act1 > 0 else 0.0) * x      # 穿过第 1 个 ReLU，乘 x
print("A 反向：梯度 = [{:.1f} {:.1f} {:.1f}]".format(dloss_dw1, dloss_dw2, dloss_dw3))

# ── 更新：各改各的，梯度大的改得多，符号决定往哪边挪 ──
w1_new = w1 - learning_rate * dloss_dw1
w2_new = w2 - learning_rate * dloss_dw2
w3_new = w3 - learning_rate * dloss_dw3
print("A 更新：w = [{:.2f} {:.2f} {:.2f}]".format(w1_new, w2_new, w3_new))

act1_new = max(w1_new * x, 0)        # 用新权重再前向一遍，看这一步到底好不好
act2_new = max(w2_new * act1_new, 0)
pred_new = w3_new * act2_new
print("A 走完一步：pred={:.1f} loss={:.1f}".format(pred_new, (pred_new - t) ** 2))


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
