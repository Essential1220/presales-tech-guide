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


import torch
torch.manual_seed(0)
d, T = 8, 40
x = torch.randn(T, d)

def grad_through_time(mode, scale):
    W = torch.randn(d, d) * scale / d ** 0.5
    h0 = torch.zeros(d, requires_grad=True)
    h = h0
    for t in range(T):
        if mode == 'tanh链(RNN)':
            h = torch.tanh(W @ h + x[t])            # 每步整体重新混合
        else:
            h = h + torch.tanh(W @ h + x[t])        # 加法主干(LSTM 细胞状态的思想)
    h.sum().backward()                              # 看 h0 有多大话语权
    return h0.grad.norm().item()

print('同样 40 步，看"第 0 步的状态"对"第 40 步输出"还有多大话语权：')
for mode in ['tanh链(RNN)', '加法主干(LSTM)']:
    for scale, tag in [(0.8, '收缩'), (1.1, '放大')]:
        g = grad_through_time(mode, scale)
        print(f'{mode}  W{tag}型: 初始状态梯度范数 = {g:.6f}')
