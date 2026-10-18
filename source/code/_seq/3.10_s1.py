import numpy as np

# Encoder 读 "I love deep learning"，四个位置的隐藏状态（4 维示意）
H = np.array([[ 0.9, 0.1, 0.0, 0.0],    # h1: I
              [ 0.0, 0.9, 0.1, 0.0],    # h2: love
              [ 0.0, 0.1, 0.9, 0.1],    # h3: deep
              [ 0.0, 0.0, 0.1, 0.9]])   # h4: learning

s_t = np.array([0.05, 0.15, 0.7, 0.1])  # 解码器当前状态（正要生成"深度"）

e = H @ s_t                             # STEP1 点积打分
a = np.exp(e) / np.exp(e).sum()         # STEP2 softmax 归一化
c = a @ H                               # STEP3 加权求和

print('打分 e   :', np.round(e, 3))
print('权重 a   :', np.round(a, 3))
print('上下文 c :', np.round(c, 3))

s_t2 = np.array([0.05, 0.05, 0.1, 0.8]) # 接着要生成"学习"
a2 = np.exp(H @ s_t2) / np.exp(H @ s_t2).sum()
print('下一权重 :', np.round(a2, 3))
