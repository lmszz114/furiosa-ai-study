import numpy as np

rng = np.random.default_rng(1)
x = rng.normal(size=(5, 3))                          # 입력 5행 3열
w1, b1 = rng.normal(size=(3, 4)), rng.normal(size=4)
w2, b2 = rng.normal(size=(4, 2)), rng.normal(size=2)

two_layers = (x @ w1 + b1) @ w2 + b2                 # 층 두 개
one_layer = x @ (w1 @ w2) + (b1 @ w2 + b2)           # 층 하나로 합친 것
print('활성화 함수 없음 :', np.allclose(two_layers, one_layer))

with_relu = np.maximum(0, x @ w1 + b1) @ w2 + b2     # 사이에 ReLU를 넣으면
print('ReLU 있음        :', np.allclose(with_relu, one_layer))
