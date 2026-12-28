import numpy as np

def split_x(data, size):
    """size 길이의 창을 한 칸씩 밀면서 자른다"""
    return np.array([data[i:i + size] for i in range(len(data) - size + 1)])

a = np.arange(1, 11)
w = split_x(a, 5)
print(w)
x, y = w[:, :-1], w[:, -1]                     # 앞 4개가 입력, 마지막이 정답
print('특성 1개 :', w.shape, '->', x.shape, y.shape)

b = np.array([np.arange(1, 11), np.arange(9, -1, -1)]).T   # (10, 2)
w = split_x(b, 5)
x, y = w[:, :-1, :], w[:, -1, 1]               # 두 특성을 보고 1번 특성을 맞힌다
print('특성 2개 :', w.shape, '->', x.shape, y.shape)
print('첫 창의 입력 :', x[0].tolist(), '/ 정답 :', y[0])
