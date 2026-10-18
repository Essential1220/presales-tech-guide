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
