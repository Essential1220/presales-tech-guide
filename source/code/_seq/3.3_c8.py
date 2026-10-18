rng = np.random.default_rng(0)
d = 512                       # 每层 512 个神经元 = fan_in
x = rng.standard_normal(d)    # 输入信号，方差约 1
for _ in range(6):            # 6 层纯线性层，不带激活，先只考察尺度本身
    W = rng.standard_normal((d, d)) * std
    v = W @ v                 # 一层：矩阵乘向量


import numpy as np

rng = np.random.default_rng(0)
d = 512                                  # 每层 512 个神经元
x = rng.standard_normal(d)               # 输入信号，方差约 1

for name, std in [("std=1.0      ", 1.0),
                  ("std=0.01     ", 0.01),
                  ("std=1/√512   ", 1 / np.sqrt(512))]:
    v = x.copy()
    trace = [float(np.var(v))]
    for _ in range(6):                   # 6 层纯线性层，每层 W ~ N(0, std²)
        W = rng.standard_normal((d, d)) * std
        v = W @ v
        trace.append(float(np.var(v)))
    print(name, "第0层 %.2f → 第3层 %.2e → 第6层 %.2e"
          % (trace[0], trace[3], trace[6]))


model = nn.Sequential(
    nn.Linear(1, 1, bias=False),   # 组件一：一个神经元（没有激活函数时它就是乘一个数）
    nn.ReLU(),                     # 组件二：弯折
    nn.Linear(1, 1, bias=False), nn.ReLU(),
    nn.Linear(1, 1, bias=False),
)


criterion = nn.MSELoss()                              # 组件三：回归用均方误差
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)   # 组件四：w ← w − η·g


loss = criterion(model(x), t)   # ① 前向：算预测和扣分
optimizer.zero_grad()           # ② 清空上一轮梯度（PyTorch 默认累加！）
loss.backward()                 # ③ 反向：自动算每个参数的梯度（3.5 讲它怎么算）
optimizer.step()                # ④ 更新：按梯度改三个权重


import torch
import torch.nn as nn

# ── 数据 ────────────────────────────────────────
x = torch.tensor([[1.0]])
t = torch.tensor([[0.0]])

# ── 网络：三层线性层夹 ReLU ───────────────────────
model = nn.Sequential(
    nn.Linear(1, 1, bias=False),   # w1
    nn.ReLU(),
    nn.Linear(1, 1, bias=False),   # w2
    nn.ReLU(),
    nn.Linear(1, 1, bias=False),   # w3
)
with torch.no_grad():              # 故意给个错误初值，让训练效果看得见
    model[0].weight.fill_(2.0)
    model[2].weight.fill_(3.0)
    model[4].weight.fill_(-1.0)

# ── 损失 + 优化器 ────────────────────────────────
criterion = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

# ── 训练 100 轮 ─────────────────────────────────
for epoch in range(100):
    loss = criterion(model(x), t)   # 前向传播 + 算损失
    optimizer.zero_grad()           # 清空上一轮梯度
    loss.backward()                 # 反向传播：自动算每个参数的梯度
    optimizer.step()                # 梯度下降：更新权重
    if epoch % 10 == 0:
        print(f"Epoch {epoch+1:3d} | 预测值: {model(x).item():7.4f} | 损失: {loss.item():.8f}")
# 36 行代码里包含了 3.3 讲的全部四个组件：神经元、激活函数、损失、优化器


W1, W2 = np.random.randn(3, 4), np.random.randn(4, 2)
two_layers = (x @ W1) @ W2          # 老老实实走两层
one_layer = x @ (W1 @ W2)           # 先把两个矩阵乘成一个 = "合并成一层"
print("两层线性 = 一层线性:", np.allclose(two_layers, one_layer))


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
