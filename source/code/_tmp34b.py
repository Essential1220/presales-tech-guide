import numpy as np

# 卷积：3×3 的"右减左"卷积核在 4×4 图上滑动，专找"左暗右亮"的竖边
img = np.array([[0, 0, 9, 9]] * 4)
kernel = np.array([[-1, 0, 1]] * 3)
fmap = np.array([[(img[i:i + 3, j:j + 3] * kernel).sum() for j in range(2)] for i in range(2)])
print("卷积特征图:\n", fmap)

# 池化：每个 2×2 小格只留最大值，4×4 压成 2×2
x = np.array([[1, 4, 2, 5], [3, 2, 1, 0], [6, 0, 1, 3], [2, 1, 2, 0]])
pooled = x.reshape(2, 2, 2, 2).max(axis=(1, 3))
print("最大池化:\n", pooled)

# RNN：h_t = tanh(w_x·x_t + w_h·h_{t-1})，只有第 1 步有输入，看记忆怎么衰减
w_x, w_h, h = 1.0, 0.5, 0.0
for t, x_t in enumerate([1, 0, 0], 1):
    h = np.tanh(w_x * x_t + w_h * h)
    print(f"h{t} = {h:.2f}")

# 梯度连乘 20 步：每步乘 0.5 会消失，乘 1.5 会爆炸；LSTM 遗忘门 0.9 能撑住
print("0.5^20 =", 0.5 ** 20, " 1.5^20 =", round(1.5 ** 20), " 0.9^20 =", round(0.9 ** 20, 3))

# 注意力：猫、坐、它三个词，每个词用 2 维向量表示
V = np.array([[1, 0], [0, 1], [1, 1]], dtype=float)
scores = V @ V.T                                   # 两两点积 = 相关程度
w2 = 2.0 ** scores / (2.0 ** scores).sum(axis=1, keepdims=True)   # 正文用 2^x 方便心算
print("注意力权重(2^x 版):\n", w2)
print("「它」的新向量:", w2[2] @ V)
we = np.exp(scores) / np.exp(scores).sum(axis=1, keepdims=True)   # 真实 softmax 用 e^x
print("「它」的权重(e^x 版):", we[2].round(3), " 新向量:", (we[2] @ V).round(3))
