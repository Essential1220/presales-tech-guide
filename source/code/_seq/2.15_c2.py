z = np.array([0.4, 1.2, -0.3, 0.9, 2.1, -1.1])
y = np.array([1, 1, 0, 1, 1, 0])
x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])   # 单特征，用来看切分点
p = 1 / (1 + np.exp(-z))
g = p - y            # 一阶：错的方向和程度
h = p * (1 - p)      # 二阶：曲率，自信样本(p近0/1)的 h 很小


lam, gamma = 1.0, 0.1
def leaf_w(G, H):        # 最优叶值 w* = -G/(H+lambda)
    return -G / (H + lam)
def score(G, H):         # 这一组叶子的 -1/2 * G^2/(H+lambda)（越小越好）
    return -0.5 * G**2 / (H + lam)
