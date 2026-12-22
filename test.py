from math import exp
import numpy as np
import matplotlib.pyplot as plt

ids = np.arange(0, 10)
rd = np.random.default_rng().integers(0, 10, 10)

# plt.bar(rd, ids)
# plt.title("K1")
# plt.xlabel("apper")
# plt.ylabel("index")
# plt.grid(True)
# plt.show()


X = np.random.randn(6, 1024)
W = np.random.randn(1024, 512)

val = np.dot(X[1, :], W[:, 2])

print(X @ W)