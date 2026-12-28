import numpy as np

x = np.array([[0, 0, 0, 0],
              [0, 1, 2, 0],
              [0, 2, 3, 0],
              [0, 0, 0, 0]])
kernel = np.array([[1, 1],
                   [1, 1]])

def convolve(x, kernel):
    k = len(kernel)
    size = len(x) - k + 1                      # 출력의 한 변
    out = np.zeros((size, size))
    for i in range(size):
        for j in range(size):
            piece = x[i:i+k, j:j+k]            # 커널 크기만큼 잘라서
            out[i, j] = np.sum(piece * kernel) # 곱한 다음 모두 더한다
    return out

print(convolve(x, kernel))
