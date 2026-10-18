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
