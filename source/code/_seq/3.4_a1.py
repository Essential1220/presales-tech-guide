scores = q @ k.T / math.sqrt(q.shape[-1])       # 相似度打分，÷√d 防数值爆炸
weights = torch.softmax(scores, dim=-1)          # 每行归一化成"注意力权重"
return weights @ v                               # 按权重把 V 汇总成新向量
