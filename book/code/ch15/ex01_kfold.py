import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_score, train_test_split

x, y = load_diabetes(return_X_y=True)
model = RandomForestRegressor(random_state=1, n_jobs=2)

#1. 한 번만 나누기: 나누는 방법에 따라 점수가 흔들린다
for seed in range(5):
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, train_size=0.8, random_state=seed)
    model.fit(x_train, y_train)
    print('random_state', seed, '/ R2 :', round(model.score(x_test, y_test), 3))

#2. 5겹 교차검증
kfold = KFold(n_splits=5, shuffle=True, random_state=1)
scores = cross_val_score(model, x, y, cv=kfold)
print('교차검증 :', scores.round(3))
print('평균 :', round(np.mean(scores), 3), '/ 표준편차 :', round(np.std(scores), 3))
