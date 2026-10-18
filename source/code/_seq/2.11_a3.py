mn, mx = X.min(axis=0), X.max(axis=0)
N = (X - mn) / (mx - mn)
print('归一化后取值范围 =', float(N.min()), '~', float(N.max()))
print('身高 1.70 米归一化后 =', round(float(N[0, 0]), 3))
