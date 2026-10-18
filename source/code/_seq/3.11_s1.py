import torch, torch.nn as nn
torch.manual_seed(0)

N, d_k = 5, 64
Q, K, V = torch.randn(N, d_k), torch.randn(N, d_k), torch.randn(N, d_k)
A = (Q @ K.T / d_k**0.5).softmax(-1)     # 缩放点积注意力：打分->缩放->归一
O = A @ V                                 # 加权求和
print('注意力权重矩阵:', tuple(A.shape), ' 每行和:', [round(s, 3) for s in A.sum(-1).tolist()])
print('输出:', tuple(O.shape))

d_model, h = 512, 8
X = torch.randn(1, N, d_model)
mha = nn.MultiheadAttention(d_model, h, batch_first=True)
out, w = mha(X, X, X)
print('多头输出:', tuple(out.shape), ' 权重:', tuple(w.shape))
print('多头参数量:', sum(p.numel() for p in mha.parameters()))
print('按 8 个 64 维小头手算:', 3 * d_model * (d_model // h) * h + 3 * d_model + d_model * d_model + d_model)
