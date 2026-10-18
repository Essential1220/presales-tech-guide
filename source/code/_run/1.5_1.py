import numpy as np

np.random.seed(0)
x = np.linspace(0, 1, 12)
y_true = 2 * x + 1                       # 真实规律：一次函数
y = y_true + np.random.normal(0, 0.15, x.shape)   # 带噪声的观测

def fit_and_err(deg):
    coef = np.polyfit(x, y, deg)                  # 用 deg 次多项式拟合
    p = np.poly1d(coef)
    train_err = np.mean((p(x) - y) ** 2)          # 训练误差
    xs = np.linspace(0, 1, 100)                   # 留出的新数据
    test_err = np.mean((p(xs) - (2 * xs + 1)) ** 2)  # 测试误差（对真实规律）
    return train_err, test_err

for deg in [1, 2, 4, 10]:
    tr, te = fit_and_err(deg)
    print(f"deg={deg:2d}  train={tr:.4f}  test={te:.4f}  "
          f"{'过拟合!' if te > tr * 3 else '健康'}")
# deg=10 时 train≈0.0038 拟合完美，test 却爆炸——模型背下了噪声
