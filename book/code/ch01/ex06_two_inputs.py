import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

tf.keras.utils.set_random_seed(1)

#1. 데이터
x = np.array([[1, 2, 3, 4, 5],
              [6, 7, 8, 9, 10]])
y = np.array([1, 2, 3, 4, 5])
print('바꾸기 전 :', x.shape)

x = x.T
print('바꾼 후   :', x.shape)
print(x)

#2. 모델 구성
model = Sequential()
model.add(Dense(10, input_dim=2))    # 열이 2개
model.add(Dense(10))
model.add(Dense(1))

#3. 컴파일, 훈련
model.compile(loss='mse', optimizer='adam')
model.fit(x, y, epochs=200, batch_size=1, verbose=0)

#4. 평가, 예측
print('loss :', round(model.evaluate(x, y, verbose=0), 6))
print('[6, 11]의 예측값 :', model.predict(np.array([[6, 11]]), verbose=0).round(2))
