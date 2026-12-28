import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

tf.keras.utils.set_random_seed(1)

#1. 데이터
x = np.array([1, 2, 3, 4, 5])
y = np.array([1, 2, 4, 3, 5])

#2. 모델 구성
model = Sequential()
model.add(Dense(8, input_dim=1))    # 첫 층에만 입력 개수를 적는다
model.add(Dense(8))
model.add(Dense(8))
model.add(Dense(1))                 # 마지막 층은 출력 개수

#3. 컴파일, 훈련
model.compile(loss='mse', optimizer='adam')
model.fit(x, y, epochs=200, verbose=0)

#4. 평가, 예측
print('loss   :', round(model.evaluate(x, y, verbose=0), 4))
print('예측값 :', model.predict(x, verbose=0).flatten().round(2))
print('가중치와 편향의 개수 :', model.count_params())
