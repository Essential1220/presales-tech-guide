"""纯 PyTorch LoRA 线性层数学演示：不是 Transformer，也不是 LLM 训练。"""
import argparse

import torch
from torch import nn
from torch.nn import functional as F


class LoRA(nn.Module):
    """列向量约定：y = Wx + (alpha/r) BAx；批量输入由 F.linear 处理。

    W[out,in] 冻结，A[r,in] 随机初始化，B[out,r] 零初始化。
    这里只演示单个线性层，不规定真实模型的适配目标（并非必须只选 Q/V）。
    """
    def __init__(self, d, out_features=None, r=8, alpha=16, dropout=0.05):
        super().__init__()
        if r <= 0:
            raise ValueError("r 必须为正整数")
        if out_features is None:
            out_features = d
        self.W = nn.Linear(d, out_features, bias=False)
        self.W.weight.requires_grad_(False)
        self.A = nn.Parameter(torch.randn(r, d) * 0.01)
        self.B = nn.Parameter(torch.zeros(out_features, r))
        self.drop = nn.Dropout(dropout)
        self.scale = alpha / r

    def forward(self, x):
        return self.W(x) + F.linear(F.linear(self.drop(x), self.A), self.B) * self.scale

    def merged_weight(self):
        """返回不修改底座的合并权重；有训练态 dropout 时不能等价合并。"""
        if self.drop.training and self.drop.p > 0:
            raise RuntimeError("请先调用 eval() 关闭 dropout 再合并")
        return (self.W.weight + self.scale * (self.B @ self.A)).detach()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA 不可用；请使用带 CUDA 的 PyTorch 或 --device cpu")
    device = torch.device(args.device)
    torch.manual_seed(0)
    layer = LoRA(16, 12, r=4, alpha=8, dropout=0.2).to(device)
    x = torch.randn(2, 5, 16, device=device)
    target = torch.randn(2, 5, 12, device=device)
    base_before = layer.W.weight.detach().clone()
    b_before = layer.B.detach().clone()

    with torch.no_grad():
        initial = layer(x)
        base = layer.W(x)
        initial_error = (initial - base).abs().max().item()
        torch.testing.assert_close(initial, base, rtol=0, atol=0)

    optimizer = torch.optim.SGD((layer.A, layer.B), lr=0.1)
    optimizer.zero_grad(set_to_none=True)
    loss = F.mse_loss(layer(x), target)
    loss.backward()
    a_grad = layer.A.grad.norm().item()
    b_grad = layer.B.grad.norm().item()
    if a_grad != 0 or b_grad == 0 or layer.W.weight.grad is not None:
        raise RuntimeError("初始梯度或基座冻结验证失败")
    optimizer.step()
    torch.testing.assert_close(layer.W.weight, base_before, rtol=0, atol=0)
    if torch.equal(layer.B, b_before):
        raise RuntimeError("B 未更新")

    layer.eval()  # 必须先关闭 dropout，才能比较两条推理路径。
    with torch.no_grad():
        adapted = layer(x)
        merged = F.linear(x, layer.merged_weight())
        merge_error = (adapted - merged).abs().max().item()
        torch.testing.assert_close(adapted, merged, rtol=1e-5, atol=1e-6)
    label = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"设备: {device} ({label})；输出形状: {tuple(adapted.shape)}")
    print(f"初始化等价最大绝对误差: {initial_error:.3e}")
    print(f"首次反传梯度范数 A={a_grad:.3e}, B={b_grad:.3e}；B 已更新，基座完全不变")
    print(f"eval 关闭 dropout 后合并最大绝对误差: {merge_error:.3e} (rtol=1e-5, atol=1e-6)")
    print("仅随机张量的一次更新验证，不证明任务质量；不下载、不联网、不写文件。")


if __name__ == "__main__":
    main()
