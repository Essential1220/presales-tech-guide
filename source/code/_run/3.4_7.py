w_x, w_h, h = 1.0, 0.5, 0.0
for t, x_t in enumerate([1, 0, 0], 1):
    h = np.tanh(w_x * x_t + w_h * h)      # 后两步没有新输入，纯靠记忆打折
