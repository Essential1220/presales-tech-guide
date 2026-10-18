w, b = np.zeros(2), 0.0
for _ in range(100):
    for xi, yi in zip(X, y):
        err = yi - step(xi @ w + b)
        w += err * xi; b += err          # 和上面感知机完全一样的规则
