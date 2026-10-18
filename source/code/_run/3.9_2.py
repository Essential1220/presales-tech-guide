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
