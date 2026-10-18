def gd(fit_y, activate, epochs=2000, lr=0.01):
    w, b = 0.0, 0.0
    n = len(X)
    for _ in range(epochs):
        pred = activate(X.ravel() * w + b)           # 前向：wx+b，再过激活
        err = pred - fit_y                           # 预测减真实
        w -= lr * (err @ X.ravel()) / n              # 梯度下降更新 w
        b -= lr * err.mean()                         # 更新 b
    return w, b
