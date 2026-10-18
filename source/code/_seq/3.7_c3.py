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


import torch
import torch.nn as nn

class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))   # 主路径：卷积 -> BN -> ReLU
        out = self.bn2(self.conv2(out))             # 主路径第二层：卷积 -> BN（先不激活）
        out = out + self.shortcut(x)                # 残差相加：F(x) + x
        out = torch.relu(out)                       # 相加之后再激活
        return out

x = torch.randn(1, 16, 32, 32)
block = BasicBlock(16, 16)
print('形状不变块:', tuple(block(x).shape), '  F(x) 与 x 直接相加')
down = BasicBlock(16, 32, stride=2)
print('下采样块:  ', tuple(down(x).shape), '  shortcut 用 1x1 卷积对齐形状')
