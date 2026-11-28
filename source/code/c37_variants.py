# -*- coding: utf-8 -*-
"""3.7 变体实测：尺寸公式、参数量对账、padding 改了会崩、卷积核取反、残差去掉。"""
import numpy as np, torch, torch.nn as nn, io, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')


def hsize(h, k, p, s):
    return (h + 2 * p - k) // s + 1


print('=== A 尺寸公式逐个代入（正文用的是 32/K3/P1/S1=32、S2=16）===')
for (h, k, p, s) in [(224, 3, 0, 2), (224, 3, 1, 2), (224, 7, 3, 2), (224, 3, 1, 1), (32, 5, 2, 1), (32, 3, 0, 1)]:
    print(f'  H={h:<4} K={k} P={p} S={s} -> {hsize(h, k, p, s)}')

print('\n=== B 参数量对账 ===')
for cin, cout, k in [(3, 16, 3), (16, 32, 3), (16, 32, 1), (512, 512, 3)]:
    c = nn.Conv2d(cin, cout, k, padding=k // 2)
    formula = cout * (cin * k * k) + cout
    print(f'  Conv2d({cin},{cout},{k}x{k}): 公式 {formula:,}  实测 {sum(p.numel() for p in c.parameters()):,}')
lin = nn.Linear(2048, 10)
print(f'  Linear(2048,10): 公式 2048*10+10 = {2048 * 10 + 10:,}  实测 {sum(p.numel() for p in lin.parameters()):,}')
print(f'  两层 3x3 vs 一层 5x5（同通道 C）: 18C^2 / 25C^2 = {18 / 25:.2f} → 省 {1 - 18 / 25:.0%}')

print('\n=== C 卷积核取反（竖直边缘核左右翻转）===')
img = np.array([[3, 0, 1, 2, 7],
                [1, 5, 8, 9, 3],
                [2, 7, 2, 5, 1],
                [0, 1, 3, 1, 7],
                [4, 2, 1, 6, 2]], dtype=float)
kernel = np.array([[-1, 0, 1]] * 3, dtype=float)
flip = kernel[:, ::-1].copy()
H, W, K, P, S = 5, 5, 3, 0, 1
ho = (H + 2 * P - K) // S + 1


def conv2d(a, k):
    o = np.zeros((ho, ho))
    for i in range(ho):
        for j in range(ho):
            o[i, j] = (a[i:i + K, j:j + K] * k).sum()
    return o


a, b = conv2d(img, kernel), conv2d(img, flip)
print('  原核输出:\n', a)
print('  左右翻转核:\n', b)
print('  是否逐元素互为相反数:', np.allclose(a, -b))

print('\n=== D padding=1 改成 0：SmallCNN 会怎样 ===')


def build(pad):
    return nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=pad), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=pad), nn.ReLU(), nn.MaxPool2d(2))


for pad in (1, 0):
    f = build(pad)
    with torch.no_grad():
        y = f(torch.randn(1, 3, 32, 32))
    print(f'  padding={pad}: 特征图 {tuple(y.shape)} → Flatten {y.numel()} 个数')
    clf = nn.Linear(32 * 8 * 8, 10)
    try:
        with torch.no_grad():
            clf(y.flatten(1))
        print('    全连接层照旧能吃下 ✓')
    except RuntimeError as e:
        print('    全连接层报错：', str(e).split('\n')[0][:110])

print('\n=== E 残差块：去掉 shortcut / bias=True 的参数量差 ===')


class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride=1, residual=True, bias=False):
        super().__init__()
        self.residual = residual
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=bias)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, stride=1, padding=1, bias=bias)
        self.bn2 = nn.BatchNorm2d(cout)
        self.shortcut = nn.Sequential()
        if residual and (stride != 1 or cin != cout):
            self.shortcut = nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride=stride, bias=bias),
                nn.BatchNorm2d(cout))

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.residual:
            out = out + self.shortcut(x)
        return torch.relu(out)


for tag, kw in (('标准（有残差）', dict(residual=True, bias=False)),
                ('删掉残差相加', dict(residual=False, bias=False)),
                ('bias=True', dict(residual=True, bias=True))):
    blk = BasicBlock(16, 32, stride=2, **kw)
    n = sum(p.numel() for p in blk.parameters())
    x = torch.randn(1, 16, 32, 32)
    print(f'  {tag:14} 参数 {n:,}  输出形状 {tuple(blk(x).shape)}')

print('\n=== F 感受野：n 层 3x3（stride 1）叠起来等于多大窗口 ===')
r = 1
for n in range(1, 5):
    r = r + (3 - 1)
    print(f'  {n} 层 3x3 堆叠 → 感受野 {r}x{r}')
print('  同通道数下：两层 3x3 = 18C^2 参数，一层 5x5 = 25C^2 → 少 %.0f%%' % ((25 - 18) / 25 * 100))

print('\n=== F2 感受野的实测版：一个脉冲过两层 3x3，被影响到的区域有多大 ===')
from torch import nn as _nn
x = torch.zeros(1, 1, 9, 9)
x[0, 0, 4, 4] = 1.0                      # 中心一个脉冲，其余全 0
c = _nn.Conv2d(1, 1, 3, padding=1, bias=False)
with torch.no_grad():
    c.weight.fill_(1.0)                   # 全 1 核：只看"谁影响谁"，不看数值意义
for n in (1, 2, 3):
    y = x
    for _ in range(n):
        y = c(y)
    nz = (y[0, 0] != 0)
    hh = int(nz.sum(1).nonzero().max() - nz.sum(1).nonzero().min() + 1)
    print(f'  {n} 层 3x3 后，脉冲影响到的区域是 {hh}x{hh}，最大响应 {y.max():.1f}（=该格路径数）')

print('\n=== E2 把主路径权重清零（模拟"这层组还没学会东西"），有没有残差的差别 ===')


def dead_block(residual):
    torch.manual_seed(0)
    b = BasicBlock(16, 32, stride=2, residual=residual)
    with torch.no_grad():                    # 主路径全部学废：卷积核=0、BN 缩放=0、平移=0
        b.conv1.weight.zero_(); b.conv2.weight.zero_()
        for bn in (b.bn1, b.bn2):
            bn.weight.fill_(0.0); bn.bias.fill_(0.0)
    x = torch.randn(1, 16, 32, 32, requires_grad=True)
    y = b(x)
    y.sum().backward()
    return y, x.grad


for tag, res in (('有残差', True), ('删掉残差相加', False)):
    y, gx = dead_block(res)
    print(f'  {tag:12} 输出非零元素比例 {(y != 0).float().mean():.1%}｜输出均值 {y.mean():.4f}｜'
          f'对输入的梯度 L2 {gx.norm().item():.4f}')
