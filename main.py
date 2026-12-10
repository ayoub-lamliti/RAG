import random
import numpy as np

l = np.array([0 + (i % 10) for i in np.arange(20)])
arr = np.ones(l.shape, dtype=bool)
ll = np.array([1, 2, 3, 4])
lll = np.array([6, 7])
arr[ll] = False
arr[lll]
print(
    l,
    arr
)
