act1 = max(w1 * x, 0)     # 2.0
act2 = max(w2 * act1, 0)  # 6.0
pred = w3 * act2          # -6.0
loss = (pred - t) ** 2    # 36.0


dloss_dpred = 2 * (pred - t)                       # -12：平方误差对预测
dloss_dw3   = dloss_dpred * act2                   # -72：w3 的输入是 act2
dloss_dact2 = dloss_dpred * w3                     # 往回传给 act2
dloss_dw2   = dloss_dact2 * (1.0 if act2 > 0 else 0.0) * act1   # 穿 ReLU 再乘输入


w1_new = w1 - learning_rate * dloss_dw1   # 2 − 0.1×36 = −1.6  ← 跨过 0 了
