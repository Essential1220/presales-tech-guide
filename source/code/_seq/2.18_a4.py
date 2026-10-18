pred = np.where((x > t) == pos_right, 1, -1)
err = float(w[pred != y].sum())                  # 加权错误率：错的地方的权重加起来
alpha = 0.5 * np.log((1 - err) / max(err, 1e-12))   # 错得少 → α 大 → 说话大声
