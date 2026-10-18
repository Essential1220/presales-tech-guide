def hist_scan(x, g, h, bins=256):
    """直方图法：先装桶，只在桶边界上试"""
    lo, hi = x.min(), x.max()
    idx = np.minimum(((x - lo) / (hi - lo) * bins).astype(int), bins - 1)
    G = np.bincount(idx, weights=g, minlength=bins)
    H = np.bincount(idx, weights=h, minlength=bins)
    GL = np.cumsum(G)[:-1]; HL = np.cumsum(H)[:-1]
    GR = G.sum() - GL;      HR = H.sum() - HL
    gain = 0.5*(GL**2/(HL+1) + GR**2/(HR+1) - (GL+GR)**2/(HL+HR+1))
    k = int(np.argmax(gain))
    thr = lo + (k + 1) / bins * (hi - lo)
    return thr, gain[k], bins - 1
