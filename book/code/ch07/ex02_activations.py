import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

functions = {
    'sigmoid': sigmoid,
    'tanh': np.tanh,
    'relu': lambda x: np.maximum(0, x),
    'leaky_relu': lambda x: np.where(x > 0, x, 0.01 * x),
    'elu': lambda x: np.where(x > 0, x, np.exp(x) - 1),
    'selu': lambda x: 1.0507 * np.where(x > 0, x, 1.6733 * (np.exp(x) - 1)),
    'silu': lambda x: x * sigmoid(x),
    'mish': lambda x: x * np.tanh(np.log1p(np.exp(x))),
}

x = np.array([-5.0, -1.0, 0.0, 1.0, 5.0])
print('x         ', x)
for name, f in functions.items():
    print(f'{name:10s}', f(x).round(3))
