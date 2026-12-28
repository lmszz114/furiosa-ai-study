import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, cross_val_predict, train_test_split
from sklearn.tree import DecisionTreeRegressor

x, y = load_diabetes(return_X_y=True)
x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.8, random_state=1)
kfold = KFold(n_splits=5, shuffle=True, random_state=1)
models = [DecisionTreeRegressor(random_state=1),
          RandomForestRegressor(random_state=1), RidgeCV()]

seen, unseen, test = [], [], []
for model in models:
    unseen.append(cross_val_predict(model, x_train, y_train, cv=kfold))  # 보지 않은 답
    model.fit(x_train, y_train)
    seen.append(model.predict(x_train))                                   # 이미 본 답
    test.append(model.predict(x_test))
    print(f'{type(model).__name__:<22} 본 데이터 {r2_score(y_train, seen[-1]):.3f}'
          f' / 보지 않은 데이터 {r2_score(y_train, unseen[-1]):.3f}')

x_test_new = np.array(test).T                                 # (샘플 수, 모델 수)
for name, columns in [('본 답으로 스태킹', seen), ('보지 않은 답으로 스태킹', unseen)]:
    x_new = np.array(columns).T
    meta = LinearRegression().fit(x_new, y_train)
    print(name, x_new.shape, '/ 모델별 가중치 :', meta.coef_.round(2),
          '/ 평가 R2 :', round(meta.score(x_test_new, y_test), 4))
