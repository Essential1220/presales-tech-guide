import numpy as np

np.random.seed(0)
x = np.linspace(0, 1, 12)
y = 2 * x + 1 + np.random.normal(0, 0.15, x.shape)   # 真规律就是一次函数 2x+1
X = np.vander(x, 11)                                  # 偏要上 10 次多项式（自找过拟合）
xs = np.linspace(0, 1, 100)                           # 测试用：把整段区间当考卷
Xs = np.vander(xs, 11)
truth = 2 * xs + 1

def ridge(X, y, lam):
    # 岭回归闭式解：w = (XᵀX + λI)⁻¹ Xᵀy。λ 加在对角线上，就是 L2 惩罚
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)

for lam in (0.0, 0.001, 0.1):
    w = ridge(X, y, lam)                              # 只换 λ，数据和模型都不动
    train_err = np.mean((X @ w - y) ** 2)             # 训练误差：在 12 个点上错多少
    test_err = np.mean((Xs @ w - truth) ** 2)         # 测试误差：在没见过的点上错多少
    print(f"λ={lam:<5} 权重范数={np.linalg.norm(w):9.1f}  train={train_err:.4f}  test={test_err:.4f}")
# λ 一大权重就被按住，训练误差略升、测试误差反降：这就是正则化换来的东西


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
