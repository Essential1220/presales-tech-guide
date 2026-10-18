import torch
import torch.nn as nn

class BasicBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        # 尺寸/通道变了才用 1×1 卷积把 x 投影成同形状，否则恒等直连
        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))   # 主路径 F(x)
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)                     # ★ 残差相加：F(x) + x
        return torch.relu(out)

block = BasicBlock(16, 32, stride=2)
y = block(torch.randn(2, 16, 32, 32))
print("输入:", (2, 16, 32, 32), "→ 输出:", tuple(y.shape))   # (2, 32, 16, 16)
print("主路径学的是 F(x)=输出-x，而不是直接学输出——梯度有了直达通道")
