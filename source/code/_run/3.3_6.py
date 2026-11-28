import torch
import torch.nn as nn


def build_model():
    """三层无偏置线性层夹 ReLU，固定初始权重以便复现实验。"""
    model = nn.Sequential(
        nn.Linear(1, 1, bias=False, device="cpu"),   # w1
        nn.ReLU(),
        nn.Linear(1, 1, bias=False, device="cpu"),   # w2
        nn.ReLU(),
        nn.Linear(1, 1, bias=False, device="cpu"),   # w3
    )
    with torch.no_grad():
        model[0].weight.fill_(2.0)
        model[2].weight.fill_(3.0)
        model[4].weight.fill_(-1.0)
    return model


def train(epochs=100, lr=0.01, target=0.0, log_every=10):
    """CPU 单样本训练；返回模型和每步更新后的记录，log_every=0 时不打印。"""
    x = torch.tensor([[1.0]], device="cpu")
    t = torch.tensor([[float(target)]], device="cpu")
    model = build_model()
    criterion = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    history = []

    for epoch in range(epochs):
        loss = criterion(model(x), t)   # 更新前：前向传播 + 算损失
        optimizer.zero_grad()           # 清空上一轮梯度
        loss.backward()                 # 反向传播：自动算每个参数的梯度
        optimizer.step()                # 梯度下降：更新权重
        with torch.no_grad():
            prediction = model(x)
            updated_loss = criterion(prediction, t)
        record = {
            "epoch": epoch + 1,
            "prediction": prediction.item(),
            "loss": updated_loss.item(),
        }
        history.append(record)
        if log_every and epoch % log_every == 0:
            print(
                f"Epoch {epoch+1:3d} | 更新后预测值: {record['prediction']:.9g}"
                f" | 更新后损失: {record['loss']:.9g}"
            )
    return model, history


if __name__ == "__main__":
    train()
