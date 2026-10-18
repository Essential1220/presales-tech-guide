import numpy as np
np.random.seed(0)
n = 500
X = np.column_stack([np.random.uniform(0, 10, n), np.ones(n)])
y = 2.5 * X[:, 0] + 3 + np.random.randn(n) * 1.5

folds = np.array_split(np.random.permutation(n), 5)
tr_rmse, te_rmse = [], []
for k in range(5):
    te_idx = folds[k]
    tr_idx = np.concatenate([folds[i] for i in range(5) if i != k])
    w, *_ = np.linalg.lstsq(X[tr_idx], y[tr_idx], rcond=None)
    tr_rmse.append(float(np.sqrt(np.mean((X[tr_idx] @ w - y[tr_idx]) ** 2))))
    te_rmse.append(float(np.sqrt(np.mean((X[te_idx] @ w - y[te_idx]) ** 2))))
print(f"训练 RMSE 均值 {np.mean(tr_rmse):.4f} | 测试 RMSE 均值 {np.mean(te_rmse):.4f} | 差距 {np.mean(te_rmse)-np.mean(tr_rmse):+.4f}")
print(f"各折测试 RMSE: {[round(v, 3) for v in te_rmse]}")
print(f"测试 RMSE std/mean = {np.std(te_rmse)/np.mean(te_rmse)*100:.1f}%（越小越稳）")
