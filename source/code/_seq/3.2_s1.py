import sys

import numpy
import pandas
import sklearn

print("Python:", sys.version.split()[0])
print("解释器在哪:", sys.executable)
print("numpy:", numpy.__version__, "pandas:", pandas.__version__,
      "sklearn:", sklearn.__version__)
