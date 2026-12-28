import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import (
    KFold, cross_val_predict, cross_val_score, train_test_split,
)
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

x, y = load_diabetes(return_X_y=True)
x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.8, random_state=1)
kfold = KFold(n_splits=5, shuffle=True, random_state=1)

# 스케일러와 모델을 하나로 묶으면 조각마다 훈련 부분으로만 fit한다
model = make_pipeline(StandardScaler(), SVR(C=30))
scores = cross_val_score(model, x_train, y_train, cv=kfold)
print('훈련 데이터로 교차검증 :', round(np.mean(scores), 4))

model.fit(x_train, y_train)                    # 훈련 데이터 전체로 다시 훈련
print('평가 데이터로 최종 확인 :', round(model.score(x_test, y_test), 4))

# 잘못된 예: 평가 데이터 89개를 다시 나눠 새 모델 5개를 훈련한다
p = cross_val_predict(model, x_test, y_test, cv=kfold)
print('cross_val_predict(x_test) :', round(r2_score(y_test, p), 4))
