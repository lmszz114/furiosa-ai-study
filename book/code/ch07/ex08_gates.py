import numpy as np
from sklearn.svm import LinearSVC

x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
gates = {'AND': [0, 0, 0, 1], 'OR': [0, 1, 1, 1], 'XOR': [0, 1, 1, 0]}

for name, y in gates.items():
    model = LinearSVC(C=100, max_iter=10000, random_state=1).fit(x, y)
    print(name, '정답', y, '예측', model.predict(x), '정확도', model.score(x, y))
