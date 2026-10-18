import sys

import numpy
import pandas
import sklearn

print("Python:", sys.version.split()[0])
print("解释器在哪:", sys.executable)
print("numpy:", numpy.__version__, "pandas:", pandas.__version__,
      "sklearn:", sklearn.__version__)


import torch

print("PyTorch Version:", torch.__version__)
print("CUDA Available:", torch.cuda.is_available())          # Windows / Linux NVIDIA 期望 True
print("MPS Available:", torch.backends.mps.is_available())   # Mac M 系列期望 True
