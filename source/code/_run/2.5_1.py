np.random.seed(0)
n = 400
X = np.random.uniform(0, 1, (n, 2))
y = (X[:, 0] + X[:, 1] > 1.0).astype(int)      # 斜线边界：x1 + x2 > 1
