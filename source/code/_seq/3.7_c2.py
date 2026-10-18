import numpy as np

img = np.array([[3,0,1,2,7],
                [1,5,8,9,3],
                [2,7,2,5,1],
                [0,1,3,1,7],
                [4,2,1,6,2]], dtype=float)
kernel = np.array([[-1,0,1],
                   [-1,0,1],
                   [-1,0,1]], dtype=float)   # 竖直边缘检测核

H, W, K, P, S = 5, 5, 3, 0, 1
H_out, W_out = (H + 2*P - K)//S + 1, (W + 2*P - K)//S + 1   # 尺寸公式
out = np.zeros((H_out, W_out))
for i in range(H_out):
    for j in range(W_out):
        out[i, j] = (img[i:i+K, j:j+K] * kernel).sum()      # 逐项乘加

hand = (img[0:3, 0:3] * kernel).sum()
print('左上角窗口手算: (-1)*3+0*0+1*1 + (-1)*1+0*5+1*8 + (-1)*2+0*7+1*2 =', hand)
print(out)


import torch, torch.nn as nn

conv = nn.Conv2d(3, 16, kernel_size=3, padding=1)
print('卷积层参数量:', sum(p.numel() for p in conv.parameters()))

x = torch.randn(1, 3, 32, 32)
y = conv(x)
print('输入', tuple(x.shape), '-> 卷积输出', tuple(y.shape))
print('MaxPool 后', tuple(nn.MaxPool2d(2)(y).shape))

class SmallCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),   # [B,3,32,32]  -> [B,16,32,32]
            nn.ReLU(),
            nn.MaxPool2d(2),                              # [B,16,32,32] -> [B,16,16,16]
            nn.Conv2d(16, 32, kernel_size=3, padding=1),  # [B,16,16,16] -> [B,32,16,16]
            nn.ReLU(),
            nn.MaxPool2d(2),                              # [B,32,16,16] -> [B,32,8,8]
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),                                 # [B,32,8,8]   -> [B,2048]
            nn.Linear(32 * 8 * 8, num_classes),           # [B,2048]     -> [B,10]
        )
    def forward(self, x):
        x = self.features(x)
        print('特征提取器输出:', tuple(x.shape))
        return self.classifier(x)

net = SmallCNN()
print('全连接层参数量:', sum(p.numel() for p in net.classifier.parameters()))
print('分类得分:', tuple(net(x).shape))
print('全网络参数总量:', sum(p.numel() for p in net.parameters()))
