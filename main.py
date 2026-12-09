import random
import numpy as np

l = [[[18 + (i % 10) for i in range(20)]]]

print(np.array(l, dtype=np.int32, ndmax=3))
