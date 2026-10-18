criterion = nn.MSELoss()                              # 组件三：回归用均方误差
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)   # 组件四：w ← w − η·g
