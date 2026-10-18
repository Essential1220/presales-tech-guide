import torch, math
torch.manual_seed(0)

# 1) 正弦位置编码
d, N = 16, 50
pe = torch.zeros(N, d)
pos = torch.arange(N).unsqueeze(1).float()
i = torch.arange(0, d, 2).float()
div = torch.exp(-math.log(10000.0) * i / d)
pe[:, 0::2] = torch.sin(pos * div)
pe[:, 1::2] = torch.cos(pos * div)
print('位置编码矩阵:', tuple(pe.shape))
cs = torch.nn.functional.cosine_similarity
print('pos3 与 pos4 相似度:', round(cs(pe[3], pe[4], dim=0).item(), 3),
      '| pos3 与 pos30:', round(cs(pe[3], pe[30], dim=0).item(), 3))

# 2) 因果掩码
N2 = 4
scores = torch.randn(N2, N2)
mask = torch.triu(torch.ones(N2, N2), diagonal=1).bool()
scores = scores.masked_fill(mask, float('-inf'))
A = scores.softmax(-1)
print('掩码后注意力权重(每行=一个词能看的范围):')
print(A.numpy().round(3))
