# 1.6 的三个数：①λ 扫描（治过拟合现场）②L1 会不会真的归零 ③手算阶梯用的 5 个权重对照
# 口径：12 个点、真规律 y=2x+1、噪声 0.15、seed=0，与正文手算同一套数
import numpy as np
np.random.seed(0)
x = np.linspace(0, 1, 12)
y = 2 * x + 1 + np.random.normal(0, 0.15, x.shape)
X = np.vander(x, 11)
xs = np.linspace(0, 1, 100)
Xs = np.vander(xs, 11)
truth = 2 * xs + 1

def ridge(X, y, lam):
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)

def lasso_cd(X, y, lam, iters=2000):
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        for j in range(X.shape[1]):
            r = y - X @ w + X[:, j] * w[j]
            rho = X[:, j] @ r
            z = X[:, j] @ X[:, j]
            w[j] = np.sign(rho) * max(abs(rho) - lam, 0) / z
    return w

print("--- A: lambda scan (block 1) ---")
for lam in (0.0, 0.001, 0.1):
    w = ridge(X, y, lam)
    print("lam=%-6s norm=%9.1f train=%.4f test=%.4f" % (
        lam, np.linalg.norm(w), np.mean((X @ w - y) ** 2), np.mean((Xs @ w - truth) ** 2)))
print("truth weights (2,1) norm =", round(float(np.linalg.norm([2, 1])), 4))

print("--- B: L1 vs L2 nonzero (block 2) ---")
for lam in (0.01, 0.1):
    w2 = ridge(X, y, lam); w1 = lasso_cd(X, y, lam)
    print("lam=%s: L2 nonzero %d/11 (norm %.2f) | L1 nonzero %d/11 (norm %.2f)" % (
        lam, np.count_nonzero(np.abs(w2) > 1e-3), np.linalg.norm(w2),
        np.count_nonzero(np.abs(w1) > 1e-3), np.linalg.norm(w1)))
print("L1 weights (lam=0.1):", np.round(lasso_cd(X, y, 0.1), 3))

print("--- C: middle tier, 5 weights by hand ---")
w = [2.0, 1.0, 0.5, 0.2, 0.1]
for k in w:
    print("w=%-5s |w|=%-5s w^2=%-6s" % (k, abs(k), k * k))
print("sum |w| =", round(sum(abs(k) for k in w), 4), " sum w^2 =", round(sum(k * k for k in w), 4))
lam = 0.1
print("lam=0.1 -> L1 penalty =", round(lam * sum(abs(k) for k in w), 4),
      " L2 penalty =", round(lam * sum(k * k for k in w), 4))
print("--- D: variant for the reader (w=(0.5,3)) ---")
v = [0.5, 3.0]
print("L1 =", round(lam * sum(abs(k) for k in v), 4), " L2 =", round(lam * sum(k * k for k in v), 4))
print("per-weight: 0.5 -> L1 %s L2 %s | 3 -> L1 %s L2 %s" % (
    lam * 0.5, lam * 0.25, lam * 3, lam * 9))
