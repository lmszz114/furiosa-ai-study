import numpy as np
from tensorflow.keras.datasets import mnist

(x_train, y_train), _ = mnist.load_data()
x = x_train[0] / 255.
print('정답 :', y_train[0], '/ 크기 :', x.shape)

def convolve(x, kernel):
    k = len(kernel)
    size = len(x) - k + 1
    return np.array([[np.sum(x[i:i+k, j:j+k] * kernel) for j in range(size)]
                     for i in range(size)])

vertical = np.array([[-1, 0, 1],               # 왼쪽은 어둡고 오른쪽은 밝은 곳
                     [-1, 0, 1],
                     [-1, 0, 1]])
horizontal = vertical.T                        # 위는 어둡고 아래는 밝은 곳

v = convolve(x, vertical)
h = convolve(x, horizontal)
print('출력 크기 :', v.shape, h.shape)
print('세로 경계 최대 :', round(v.max(), 2), '/ 가로 경계 최대 :', round(h.max(), 2))
