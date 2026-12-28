import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

x, y = load_digits(return_X_y=True)
x_train, x_test, y_train, y_test = train_test_split(
    x / 16, y, test_size=0.3, stratify=y, random_state=0)
model = MLPClassifier((128, 64), max_iter=300, random_state=0).fit(x_train, y_train)

weights = [w.copy() for w in model.coefs_]         # 훈련이 끝난 가중치
count = sum(w.size for w in weights)
print(f'가중치 {count}개, 원래 정확도 {model.score(x_test, y_test):.4f}')

for bits in [8, 6, 4, 3, 2]:
    limit = 2 ** (bits - 1) - 1
    for i, w in enumerate(weights):
        scale = np.abs(w).max() / limit
        model.coefs_[i] = np.round(w / scale).clip(-limit, limit) * scale
    size = count * bits / 8 / 1000
    print(f'{bits}비트 : {size:5.1f}KB  정확도 {model.score(x_test, y_test):.4f}')
