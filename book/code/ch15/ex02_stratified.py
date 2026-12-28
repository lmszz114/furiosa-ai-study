import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier

x, y = load_iris(return_X_y=True)                  # 0, 1, 2가 50개씩 순서대로 들어 있다
model = DecisionTreeClassifier(random_state=1)

for name, cv in [
    ('KFold, 섞지 않음', KFold(n_splits=3)),
    ('KFold, 섞음', KFold(n_splits=3, shuffle=True, random_state=1)),
    ('StratifiedKFold', StratifiedKFold(n_splits=3, shuffle=True, random_state=1)),
]:
    print(name, cross_val_score(model, x, y, cv=cv).round(3))
    for _, test in cv.split(x, y):
        print('   평가 조각의 종류별 개수 :', np.bincount(y[test], minlength=3))
