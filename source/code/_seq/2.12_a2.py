for step in range(10):                                       # ② 交替迭代
    d = np.linalg.norm(X[:, None] - centers[None], axis=2)   # 每点到每中心的距离
    labels = d.argmin(axis=1)                                # 归给最近的中心
