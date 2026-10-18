h_or  = step(X @ np.array([1, 1]) - 0.5)     # 至少一个是 1
h_and = step(X @ np.array([1, 1]) - 1.5)     # 两个都是 1
out   = step(h_or - h_and - 0.5)             # 是或、但不是与 = 异或
