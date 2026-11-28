import numpy as np


def sig(z):
    return 1.0 / (1.0 + np.exp(-z))


def make(n, seed, r=1.0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-2, 2, (n, 2))
    y = (np.sqrt((X ** 2).sum(1)) < r).astype(float)
    return X, y


def fit_logistic(F, y, steps=3000, lr=0.5):
    F = np.c_[F, np.ones(len(F))]
    w = np.zeros(F.shape[1])
    for _ in range(steps):
        w -= lr * F.T @ (sig(F @ w) - y) / len(y)
    return lambda G: sig(np.c_[G, np.ones(len(G))] @ w)


def fit_twonet(X, y, hid=16, steps=5000, lr=1.0, seed=0):
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0, 0.5, (2, hid))
    b1 = np.zeros(hid)
    W2 = rng.normal(0, 0.5, hid)
    b2 = 0.0
    for _ in range(steps):
        h = np.tanh(X @ W1 + b1)
        g = (sig(h @ W2 + b2) - y) / len(y)
        gh = np.outer(g, W2) * (1 - h ** 2)
        W2 -= lr * h.T @ g
        b2 -= lr * g.sum()
        W1 -= lr * X.T @ gh
        b1 -= lr * gh.sum(0)
    return lambda G: sig(np.tanh(G @ W1 + b1) @ W2 + b2)


def r2(X):
    return (X ** 2).sum(1, keepdims=True)


def compare(n_train=400, n_test=10000, seed=0):
    Xtr, ytr = make(n_train, seed)
    Xte, yte = make(n_test, seed + 1000)
    acc = lambda f, A, y: float(np.mean((f(A) > 0.5) == y))
    majority = float(ytr.mean() >= 0.5)  # Choose from training labels only.
    rows = {"多数类基线": (float(np.mean(ytr == majority)), float(np.mean(yte == majority)))}
    f = fit_logistic(Xtr, ytr)
    rows["逻辑回归 + 原始坐标"] = (acc(f, Xtr, ytr), acc(f, Xte, yte))
    f = fit_logistic(r2(Xtr), ytr)
    rows["逻辑回归 + r²"] = (acc(lambda A: f(r2(A)), Xtr, ytr), acc(lambda A: f(r2(A)), Xte, yte))
    f = fit_twonet(Xtr, ytr, seed=seed)
    rows["两层网络 + 原始坐标"] = (acc(f, Xtr, ytr), acc(f, Xte, yte))
    return rows


def main():
    for seed in (0, 1, 2):
        print(f"seed={seed}")
        for name, (tr, te) in compare(seed=seed).items():
            print(f"  {name:12s} 训练集 {tr:.4f}  测试集 {te:.4f}")


if __name__ == "__main__":
    main()
