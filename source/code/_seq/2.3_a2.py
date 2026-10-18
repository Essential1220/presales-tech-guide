for lr in [5e-5, 8e-5]:
    W = np.zeros(3)
    for _ in range(50):
        W = W - lr * grad(W)
    L = loss(W)
    print(f"GD     lr={lr:g}   50 步后 loss = {L:.3g}", "（稳定）" if L < 1e6 else "（发散！）")
