import numpy as np
np.random.seed(0)
x = np.linspace(0, 1, 12)
y = 2 * x + 1 + np.random.normal(0, 0.15, x.shape)
X = np.vander(x, 11)          # 列的顺序是 x¹⁰, x⁹, … , x¹, x⁰（最高次在最左边）

def ridge(X, y, lam):
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)

def lasso_cd(X, y, lam, iters=2000):
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        for j in range(X.shape[1]):          # 逐个坐标轮着优化
            r = y - X @ w + X[:, j] * w[j]   # 先把第 j 列的贡献撤掉
            rho = X[:, j] @ r                # 这一列还能解释多少残差
            z = X[:, j] @ X[:, j]            # 这一列自身的能量，用来把量纲除回来
            w[j] = np.sign(rho) * max(abs(rho) - lam, 0) / z   # 恒定推力：顶不住 λ 就归零
    return w

for lam in (0.01, 0.1):
    w2 = ridge(X, y, lam)
    w1 = lasso_cd(X, y, lam)
    n2 = np.count_nonzero(np.abs(w2) > 1e-3)
    n1 = np.count_nonzero(np.abs(w1) > 1e-3)
    print(f"λ={lam}:  L2 非零权重 {n2}/11（范数 {np.linalg.norm(w2):.2f}） | "
          f"L1 非零权重 {n1}/11（范数 {np.linalg.norm(w1):.2f}）")
print("L1 权重(λ=0.1):", np.round(lasso_cd(X, y, 0.1), 3))
