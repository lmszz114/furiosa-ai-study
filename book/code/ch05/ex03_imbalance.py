import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

# 100명 가운데 10명만 1
y_true = np.array([1] * 10 + [0] * 90)

all_zero = np.zeros(100, dtype=int)                       # 무조건 0이라고 답한다
model = np.array([1] * 7 + [0] * 3 + [1] * 5 + [0] * 85)  # 7명을 찾고 5명을 잘못 짚는다

for name, y_pred in [('all_zero', all_zero), ('model', model)]:
    print(name)
    print('  accuracy  :', round(accuracy_score(y_true, y_pred), 3))
    print('  precision :', round(precision_score(y_true, y_pred, zero_division=0), 3))
    print('  recall    :', round(recall_score(y_true, y_pred), 3))
    print('  f1        :', round(f1_score(y_true, y_pred), 3))
