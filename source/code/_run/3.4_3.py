out = torch.relu(self.bn1(self.conv1(x)))   # 主路径 F(x)：卷积→归一化→弯折
out = self.bn2(self.conv2(out))
out += self.shortcut(x)                     # ★ 就这一行：F(x) + x
return torch.relu(out)
