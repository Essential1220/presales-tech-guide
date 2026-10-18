def run(opt, lr, max_steps=200000):
    W = np.zeros(3); v = np.zeros(3); s = np.zeros(3)
    b1, b2, eps = 0.9, 0.999, 1e-8
    for t in range(1, max_steps + 1):
        g = grad(W)
        if   opt == 'GD':       W = W - lr * g
        elif opt == 'Momentum': v = 0.9 * v - lr * g; W = W + v
        elif opt == 'AdaGrad':  s = s + g * g;         W = W - lr * g / (np.sqrt(s) + eps)
        elif opt == 'RMSProp':  s = 0.9 * s + 0.1 * g * g; W = W - lr * g / (np.sqrt(s) + eps)
        elif opt == 'Adam':
            v = b1 * v + (1 - b1) * g
            s = b2 * s + (1 - b2) * g * g
            W = W - lr * (v / (1 - b1 ** t)) / (np.sqrt(s / (1 - b2 ** t)) + eps)
        if loss(W) <= 200:
            return f"第 {t} 步到位"
    return f"{max_steps} 步仍未到位（loss = {loss(W):.0f}，越走越慢）"

for opt, lr in [('GD', 5e-5), ('Momentum', 8e-6), ('AdaGrad', 2.0), ('RMSProp', 0.002), ('Adam', 0.1)]:
    print(f"{opt:<9} lr={lr:<8g} {run(opt, lr)}")
