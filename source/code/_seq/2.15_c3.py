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


order = np.argsort(x)
xs, gs, hs = x[order], g[order], h[order]
rows = []
for i in range(len(xs) - 1):
    if xs[i] == xs[i+1]:
        continue                                  # 两个点数值相同，切了等于没切
    GL, HL = gs[:i+1].sum(), hs[:i+1].sum()
    GR, HR = gs[i+1:].sum(), hs[i+1:].sum()
    gain = 0.5 * (GL**2/(HL+lam) + GR**2/(HR+lam) - (GL+GR)**2/(HL+HR+lam)) - gamma
    rows.append(((xs[i]+xs[i+1])/2, GL, HL, GR, HR, gain))
best = max(rows, key=lambda r: r[5])
