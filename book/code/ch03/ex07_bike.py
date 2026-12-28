import sys
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import mean_squared_error, r2_score, mean_squared_log_error
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

ACT = sys.argv[1] if len(sys.argv) > 1 else 'relu'    # linear 또는 relu
USE_HOUR = 'hour' in sys.argv                         # 시각 열을 만들지 여부
tf.keras.utils.set_random_seed(1)

#1. 데이터
path = './data/bike/'
train_csv = pd.read_csv(path + 'train.csv', index_col=0)
x = train_csv.drop(['casual', 'registered', 'count'], axis=1)
y = train_csv['count']
if USE_HOUR:
    x['hour'] = pd.to_datetime(x.index).hour
print(x.shape, y.shape, '빈 값 :', x.isna().sum().sum())

x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.75, random_state=7777,
)

#2. 모델 구성
model = Sequential()
model.add(Dense(64, activation=ACT, input_dim=x.shape[1]))
model.add(Dense(64, activation=ACT))
model.add(Dense(1))

#3. 컴파일, 훈련
model.compile(loss='mse', optimizer='adam')
model.fit(x_train, y_train, epochs=20, batch_size=32, verbose=0)

#4. 평가, 예측
y_predict = model.predict(x_test, verbose=0).reshape(-1)
print('음수 예측 :', (y_predict < 0).sum(), '개 / 최솟값 :',
      round(float(y_predict.min()), 2))

y_predict = np.clip(y_predict, 0, None)     # 음수를 0으로 바꾼다
print('RMSE  :', round(np.sqrt(mean_squared_error(y_test, y_predict)), 2))
print('R2    :', round(r2_score(y_test, y_predict), 4))
print('RMSLE :', round(np.sqrt(mean_squared_log_error(y_test, y_predict)), 4))
