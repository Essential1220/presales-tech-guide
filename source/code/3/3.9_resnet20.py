import torch
import torch.nn as nn


class BasicBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        if stride == 1 and in_ch == out_ch:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False), nn.BatchNorm2d(out_ch))

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return torch.relu(out + self.shortcut(x))


def stage(in_ch, out_ch, stride):
    return nn.Sequential(BasicBlock(in_ch, out_ch, stride), BasicBlock(out_ch, out_ch), BasicBlock(out_ch, out_ch))


def resnet20(num_classes=10):
    return nn.Sequential(
        nn.Sequential(nn.Conv2d(3, 16, 3, 1, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU()),
        stage(16, 16, 1),
        stage(16, 32, 2),
        stage(32, 64, 2),
        nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, num_classes)),
    )


def stage_shapes(model, batch=4):
    x = torch.randn(batch, 3, 32, 32)
    shapes = []
    with torch.no_grad():
        for part in model:
            x = part(x)
            shapes.append(tuple(x.shape))
    return shapes


def main():
    torch.manual_seed(0)
    model = resnet20()
    names = ["开头", "第 1 组", "第 2 组", "第 3 组", "结尾"]
    for name, shape in zip(names, stage_shapes(model)):
        print(f"{name}: {shape}")
    print("参数总数", sum(p.numel() for p in model.parameters()))


if __name__ == "__main__":
    main()
