score += alpha * pred
w = w * np.exp(-alpha * y * pred)    # y·pred：判对=+1（降权），判错=-1（升权）
w /= w.sum()                         # 重新归一，权重继续加起来等于 1
