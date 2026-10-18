idx = np.arange(10)
for k in range(5):
    val = idx[k * 2: k * 2 + 2]          # 本折的验证集（2 个）
    train = np.concatenate([idx[:k * 2], idx[k * 2 + 2:]])  # 其余 8 个当训练集
    print('第', k + 1, '折 验证 =', val.tolist(), ' 训练 =', train.tolist())
