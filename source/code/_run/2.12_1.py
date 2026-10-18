X = np.array([[1, 2], [1.5, 1.8], [5, 8], [8, 8],
              [1, 0.6], [9, 11], [8, 2], [10, 2], [9, 3]])   # 9 个客户（消费, 频次）

K = 3
np.random.seed(1)
centers = X[np.random.choice(len(X), K, replace=False)]      # ① 随机选 K 个中心
