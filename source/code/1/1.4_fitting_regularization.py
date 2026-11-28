"""1.4—1.5：固定种子复算拟合、重复采样、岭回归与 Lasso；无外部数据。"""
import numpy as np


def sample(seed=0):
    x = np.linspace(0, 1, 12)
    y = 2 * x + 1 + np.random.RandomState(seed).normal(0, 0.15, len(x))
    return x, y


def fit_polynomial(x, y, degree, penalty=0):
    """最小化平方误差之和 + penalty*系数平方和，包括常数项。

    用增广最小二乘而不是先求 X.T@X 再求逆，避免进一步放大病态性。
    列顺序为 x**degree 到 x**0；本实验不对这些列标准化。
    """
    design = np.vander(x, degree + 1)
    if penalty < 0:
        raise ValueError("惩罚强度不能为负")
    if penalty:
        design = np.vstack((design, np.sqrt(penalty) * np.eye(degree + 1)))
        y = np.concatenate((y, np.zeros(degree + 1)))
    return np.linalg.lstsq(design, y, rcond=None)[0]


def errors(x, y, weights):
    grid = np.linspace(0, 1, 100)
    train = np.mean((np.polyval(weights, x) - y) ** 2)
    clean = np.mean((np.polyval(weights, grid) - (2 * grid + 1)) ** 2)
    return float(train), float(clean)


def repeated_fits(seed=0, repeats=200):
    """另起随机流，固定 x，每轮两模型共用一批新噪声；标准差除以 repeats。"""
    rng = np.random.RandomState(seed)
    x = np.linspace(0, 1, 12)
    values = {1: [], 10: []}
    clean_errors = {1: [], 10: []}
    for _ in range(repeats):
        y = 2 * x + 1 + rng.normal(0, 0.15, len(x))
        for degree in values:
            weights = fit_polynomial(x, y, degree)
            values[degree].append(np.polyval(weights, 0.95))
            clean_errors[degree].append(errors(x, y, weights)[1])
    return {degree: (float(np.mean(values[degree])), float(np.std(values[degree])),
                     float(np.mean(clean_errors[degree]))) for degree in values}


def lasso_weights(x, y, penalty):
    """同样最小化 SSE + penalty*L1；sklearn 的数据项是 SSE/(2n)。"""
    from sklearn.linear_model import Lasso
    model = Lasso(alpha=penalty / (2 * len(x)), fit_intercept=False,
                  max_iter=100000, tol=1e-10)
    model.fit(np.vander(x, 11), y)
    if model.n_iter_ == model.max_iter:
        raise RuntimeError("Lasso 未收敛，不能据此报告非零系数数量")
    return model.coef_


def main():
    x, y = sample()
    print("1.4：RandomState(0)，12 个带噪声点；干净网格误差不是业务测试分数")
    for degree in (1, 2, 4, 10):
        weights = fit_polynomial(x, y, degree)
        train, clean = errors(x, y, weights)
        print(f"  次数 {degree:2}：训练 {train:.4f}，干净网格 {clean:.4f}，"
              f"x=0.95 预测 {np.polyval(weights, 0.95):.3f}")
    print("  10 次系数前四项：", np.round(fit_polynomial(x, y, 10)[:4], 1))
    for degree, (mean, std, clean) in repeated_fits().items():
        print(f"  重复200次，次数{degree}：均值 {mean:.3f}，标准差 {std:.3f}，"
              f"平均干净网格误差 {clean:.4f}")
    x1, y1 = sample(1)
    for degree in (1, 10):
        train, clean = errors(x1, y1, fit_polynomial(x1, y1, degree))
        print(f"  换 seed=1，次数{degree}：训练 {train:.4f}，干净网格 {clean:.4f}")
    print("1.5：岭回归，全部11个系数参与惩罚，数据损失按求和")
    for penalty in (0, 0.001, 0.01, 0.1, 1, 10):
        weights = fit_polynomial(x, y, 10, penalty)
        train, clean = errors(x, y, weights)
        print(f"  lambda={penalty:g}：范数 {np.linalg.norm(weights):.1f}，"
              f"训练 {train:.4f}，干净网格 {clean:.4f}")
    for penalty in (0.01, 0.1):
        ridge = fit_polynomial(x, y, 10, penalty)
        lasso = lasso_weights(x, y, penalty)
        print(f"  lambda={penalty:g}：L2/L1 非零数（绝对值>0.001）"
              f" {np.count_nonzero(abs(ridge) > 0.001)}/{np.count_nonzero(abs(lasso) > 0.001)}")
        print("    L1系数（最高次到常数）：", np.round(lasso, 5))


if __name__ == "__main__":
    main()
