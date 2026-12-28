import numpy as np
import tensorflow as tf
from sklearn.datasets import load_diabetes
from sklearn.model_selection import KFold, ParameterSampler, train_test_split
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
from tensorflow.keras import Input
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam

def build_model(node, drop, lr, activation):
    model = Sequential([
        Input(shape=(10,)),
        Dense(node, activation=activation), Dropout(drop),
        Dense(node // 2, activation=activation), Dense(1),
    ])
    model.compile(loss='mse', optimizer=Adam(lr))
    return model

def train(params, x, y):
    """스케일러와 모델을 훈련해 예측 함수를 돌려준다"""
    tf.keras.utils.set_random_seed(1)
    params = dict(params)
    batch = params.pop('batch_size')
    scaler = StandardScaler().fit(x)
    model = build_model(**params)
    model.fit(scaler.transform(x), y, epochs=40, batch_size=batch, verbose=0)
    return lambda new: model.predict(scaler.transform(new), verbose=0).ravel()

#1. 데이터
x, y = load_diabetes(return_X_y=True)
x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.8, random_state=1)

#2. 후보: 3 x 3 x 3 x 2 x 2 = 108가지 가운데 8가지만 뽑는다
space = {'node': [16, 32, 64], 'drop': [0.0, 0.2, 0.4], 'lr': [0.01, 0.003, 0.001],
         'activation': ['relu', 'elu'], 'batch_size': [16, 32]}
result = []
for params in ParameterSampler(space, n_iter=8, random_state=1):
    scores = []
    for tr, va in KFold(3, shuffle=True, random_state=1).split(x_train):
        predict = train(params, x_train[tr], y_train[tr])
        scores.append(r2_score(y_train[va], predict(x_train[va])))
    result.append((np.mean(scores), params))
    print(round(np.mean(scores), 4), params)

#3. 가장 좋은 조합으로 다시 훈련해 평가한다
score, params = max(result, key=lambda r: r[0])
predict = train(params, x_train, y_train)
print('가장 좋은 교차검증 점수 :', round(score, 4),
      '/ 평가 데이터 :', round(r2_score(y_test, predict(x_test)), 4))
