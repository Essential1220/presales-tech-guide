# 3.5 反向传播：手推梯度 + 数值梯度对账（正文两段代码就是这里的 A 和 B）
# 口径：3 层、每层 1 个神经元的小网络，故意给一组错的初始权重，全程只用 numpy。
import numpy as np

x, t = 1.0, 0.0                      # 输入 1，希望网络输出 0
w1, w2, w3 = 2.0, 3.0, -1.0          # 三个权重，故意给错
learning_rate = 0.1                  # 每一步迈多大

# ── A 块：前向传播，把每一步的中间值记下来（反向时要用来算放大倍数）──
act1 = max(w1 * x, 0)                # ReLU：负数变 0，正数原样通过
act2 = max(w2 * act1, 0)
pred = w3 * act2
loss = (pred - t) ** 2               # 平方误差：预测离目标越远，罚得越重
print("A 前向：act1={:.1f} act2={:.1f} pred={:.1f} loss={:.1f}".format(act1, act2, pred, loss))

# ── A 块：反向传播，从损失往回逐层乘放大倍数（每步只用上一层的结果）──
dloss_dpred = 2 * (pred - t)                       # 平方误差对预测的放大倍数
dloss_dw3 = dloss_dpred * act2                     # w3 直接连着输出，乘它的输入 act2
dloss_dact2 = dloss_dpred * w3                     # 往回传给 act2，乘 w3
dloss_dw2 = dloss_dact2 * (1.0 if act2 > 0 else 0.0) * act1   # 穿过 ReLU，再乘 w2 的输入 act1
dloss_dact1 = dloss_dact2 * (1.0 if act2 > 0 else 0.0) * w2
dloss_dw1 = dloss_dact1 * (1.0 if act1 > 0 else 0.0) * x      # 穿过第 1 个 ReLU，乘 w1 的输入 x
print("A 反向：梯度 = [{:.1f} {:.1f} {:.1f}]".format(dloss_dw1, dloss_dw2, dloss_dw3))

# ── A 块：梯度下降，各改各的 ──
w1_new = w1 - learning_rate * dloss_dw1
w2_new = w2 - learning_rate * dloss_dw2
w3_new = w3 - learning_rate * dloss_dw3
print("A 更新：w = [{:.2f} {:.2f} {:.2f}]".format(w1_new, w2_new, w3_new))

# 用新权重再前向一遍，看损失降到多少
act1_new = max(w1_new * x, 0)
act2_new = max(w2_new * act1_new, 0)
pred_new = w3_new * act2_new
print("A 走完一步：pred={:.1f} loss={:.1f}".format(pred_new, (pred_new - t) ** 2))

# ── B 块：数值梯度对账。不推导任何公式，把权重往两边各推一点点，看损失变多少 ──
def forward_loss(w1_here, w2_here, w3_here):
    """给一组权重，返回前向一遍的损失。数值梯度只需要这一个函数，不需要任何求导公式"""
    a1 = max(w1_here * x, 0)
    a2 = max(w2_here * a1, 0)
    return (w3_here * a2 - t) ** 2

epsilon = 1e-4
weights = np.array([w1, w2, w3])
manual = np.array([dloss_dw1, dloss_dw2, dloss_dw3])
numeric = np.zeros(3)
for i in range(3):
    up = weights.copy()
    down = weights.copy()
    up[i] += epsilon
    down[i] -= epsilon
    numeric[i] = (forward_loss(*up) - forward_loss(*down)) / (2 * epsilon)

print("B 手推梯度:", manual)
print("B 数值梯度:", numeric)
print("B 最大差值:", np.abs(manual - numeric).max())
