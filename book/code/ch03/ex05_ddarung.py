import os
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

tf.keras.utils.set_random_seed(1)

#1. 데이터
path = './data/ddarung/'
train_csv = pd.read_csv(path + 'train.csv', index_col=0)
test_csv = pd.read_csv(path + 'test.csv', index_col=0)
submission = pd.read_csv(path + 'submission.csv', index_col=0)

train_csv = train_csv.dropna()              # 훈련 데이터는 빈 값이 있는 행을 지운다
x = train_csv.drop(['count'], axis=1)       # count를 뺀 나머지가 입력
y = train_csv['count']                      # count가 정답
print(x.shape, y.shape)

test_csv = test_csv.fillna(x.mean())        # 제출용은 훈련 데이터의 평균으로 채운다
print('남은 빈 값 :', test_csv.isna().sum().sum())

x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.8, random_state=484,
)

#2. 모델 구성
model = Sequential()
model.add(Dense(64, activation='relu', input_dim=9))
model.add(Dense(64, activation='relu'))
model.add(Dense(1))

#3. 컴파일, 훈련
model.compile(loss='mse', optimizer='adam')
model.fit(x_train, y_train, epochs=100, batch_size=16, verbose=0)

#4. 평가, 예측
y_predict = model.predict(x_test, verbose=0)
print('RMSE :', round(np.sqrt(mean_squared_error(y_test, y_predict)), 2))
print('R2   :', round(r2_score(y_test, y_predict), 4))

#5. 제출 파일
y_submit = model.predict(test_csv, verbose=0)
submission['count'] = y_submit
os.makedirs(path + 'submit', exist_ok=True)
submission.to_csv(path + 'submit/submit_01.csv')
print(submission.head(3))
