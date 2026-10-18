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
