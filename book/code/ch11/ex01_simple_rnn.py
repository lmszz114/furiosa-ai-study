import numpy as np
import tensorflow as tf
from tensorflow.keras import Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, SimpleRNN

tf.keras.utils.set_random_seed(1)

#1. 데이터
x = np.array([[1, 2, 3], [2, 3, 4], [3, 4, 5], [4, 5, 6],
              [5, 6, 7], [6, 7, 8], [7, 8, 9]], dtype='float32')
y = np.array([4, 5, 6, 7, 8, 9, 10], dtype='float32')
x = x.reshape(7, 3, 1)                         # 샘플 7개, 시점 3개, 특성 1개
print(x.shape, y.shape)

#2. 모델 구성
model = Sequential()
model.add(Input(shape=(3, 1)))
model.add(SimpleRNN(32))
model.add(Dense(16, activation='relu'))
model.add(Dense(1))

#3. 컴파일, 훈련
model.compile(loss='mse', optimizer='adam')
model.fit(x, y, epochs=300, batch_size=2, verbose=0)

#4. 평가, 예측
print('loss :', round(model.evaluate(x, y, verbose=0), 5))
x_predict = np.array([8, 9, 10], dtype='float32').reshape(1, 3, 1)
print('8, 9, 10 다음 :', round(float(model.predict(x_predict, verbose=0)[0, 0]), 3))
