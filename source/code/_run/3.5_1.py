act1 = max(w1 * x, 0)     # 2.0
act2 = max(w2 * act1, 0)  # 6.0
pred = w3 * act2          # -6.0
loss = (pred - t) ** 2    # 36.0
