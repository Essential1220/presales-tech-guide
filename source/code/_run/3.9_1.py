import torch
import torch.nn as nn

rnn = nn.RNN(input_size=8, hidden_size=16, batch_first=True)
x = torch.randn(1, 5, 8)          # 一句话 5 个词，每词 8 维词向量
out, h_n = rnn(x)
print('逐步输出', tuple(out.shape), '末步状态', tuple(h_n.shape))
print('RNN 参数量:', sum(p.numel() for p in rnn.parameters()))
x20 = torch.randn(1, 20, 8)
print('句子变长到 20 词，参数量不变:',
      sum(p.numel() for p in nn.RNN(8, 16, batch_first=True).parameters()))

lstm = nn.LSTM(input_size=8, hidden_size=16, batch_first=True)
print('LSTM 参数量:', sum(p.numel() for p in lstm.parameters()))
