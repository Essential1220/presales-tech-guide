loss = criterion(model(x), t)   # ① 前向：算预测和扣分
optimizer.zero_grad()           # ② 清空上一轮梯度（PyTorch 默认累加！）
loss.backward()                 # ③ 反向：自动算每个参数的梯度（3.5 讲它怎么算）
optimizer.step()                # ④ 更新：按梯度改三个权重
