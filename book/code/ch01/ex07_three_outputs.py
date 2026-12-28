import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

tf.keras.utils.set_random_seed(1)

#1. 데이터
x = np.array(range(10))                             # 0 ~ 9
y = np.array([range(1, 11),                         # 1, 2, ..., 10
              range(10, 0, -1),                     # 10, 9, ..., 1
              range(9, -1, -1)]).T                  # 9, 8, ..., 0
print(x.shape, y.shape)

#2. 모델 구성
model = Sequential()
model.add(Dense(10, input_dim=1))
model.add(Dense(10))
model.add(Dense(3))    # 출력이 3개

#3. 컴파일, 훈련
model.compile(loss='mse', optimizer='adam')
model.fit(x, y, epochs=200, batch_size=1, verbose=0)

#4. 평가, 예측
print('loss :', round(model.evaluate(x, y, verbose=0), 6))
print('10의 예측값 :', model.predict(np.array([10]), verbose=0).round(2))
