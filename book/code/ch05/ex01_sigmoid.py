import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

for z in [-100, -5, -1, 0, 1, 5]:
    print(f'{z:5d} -> {sigmoid(z):.4f}')
