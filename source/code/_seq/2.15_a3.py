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
