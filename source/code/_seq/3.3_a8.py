import numpy as np

np.random.seed(0)
x = np.random.randn(5, 3)                      # 5 条样本，每条 3 个特征

# 1) 没有激活函数：两层线性层叠起来，等于一层
W1, W2 = np.random.randn(3, 4), np.random.randn(4, 2)
two_layers = (x @ W1) @ W2
one_layer = x @ (W1 @ W2)                      # 把两个权重矩阵先乘成一个
print("两层线性 = 一层线性:", np.allclose(two_layers, one_layer))

# 中间夹一个 ReLU，就再也合并不成一层了
relu = lambda z: np.maximum(z, 0)
print("夹了 ReLU 还相等吗:", np.allclose(relu(x @ W1) @ W2, one_layer))

# 2) 几个激活函数的实际输出
z = np.array([-2.0, 0.0, 2.0])
print("sigmoid:", (1 / (1 + np.exp(-z))).round(2))
print("tanh:   ", np.tanh(z).round(2))
print("relu:   ", relu(z))

# 3) Softmax：把三个类别的打分变成概率
s = np.array([2.0, 1.0, 0.0])
print("softmax:", (np.exp(s) / np.exp(s).sum()).round(3))

# 4) 交叉熵：给正确答案的概率越低，罚得越狠
for p in (0.9, 0.5, 0.1):
    print(f"正确类概率 {p} → 交叉熵 {-np.log(p):.3f}")
