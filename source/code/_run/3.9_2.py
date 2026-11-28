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

print('同样 40 步，测末状态之和对初始状态的梯度范数：')
print('加法主干只是残差链，不是完整 LSTM；四组 W 分别抽样，不是严格配对对照。')
print('scale 是初始化缩放系数，不保证逐步收缩或放大；本例不更新参数。')
for mode in ['tanh链(RNN)', '加法主干(残差)']:
    for scale in (0.8, 1.1):
        g = grad_through_time(mode, scale)
        print(f'{mode}  scale={scale}: 初始状态梯度范数 = {g:.6e}')
