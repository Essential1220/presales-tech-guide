lam, gamma = 1.0, 0.1
def leaf_w(G, H):        # 最优叶值 w* = -G/(H+lambda)
    return -G / (H + lam)
def score(G, H):         # 这一组叶子的 -1/2 * G^2/(H+lambda)（越小越好）
    return -0.5 * G**2 / (H + lam)
