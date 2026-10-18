W1, W2 = np.random.randn(3, 4), np.random.randn(4, 2)
two_layers = (x @ W1) @ W2          # 老老实实走两层
one_layer = x @ (W1 @ W2)           # 先把两个矩阵乘成一个 = "合并成一层"
print("两层线性 = 一层线性:", np.allclose(two_layers, one_layer))
