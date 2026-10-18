import torch

print("PyTorch Version:", torch.__version__)
print("CUDA Available:", torch.cuda.is_available())          # Windows / Linux NVIDIA 期望 True
print("MPS Available:", torch.backends.mps.is_available())   # Mac M 系列期望 True
