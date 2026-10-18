rng = np.random.default_rng(0)
d = 512                       # 每层 512 个神经元 = fan_in
x = rng.standard_normal(d)    # 输入信号，方差约 1
for _ in range(6):            # 6 层纯线性层，不带激活，先只考察尺度本身
    W = rng.standard_normal((d, d)) * std
    v = W @ v                 # 一层：矩阵乘向量
