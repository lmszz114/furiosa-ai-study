import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam

tf.keras.utils.set_random_seed(1)

#1. 데이터
x = np.array([1, 2, 3, 4, 5, 6])
y = np.array([1, 2, 3, 4, 5, 6])

#2. 모델 구성
model = Sequential()
model.add(Dense(1, input_dim=1))

#3. 컴파일, 훈련
model.compile(loss='mse', optimizer=Adam(learning_rate=0.1))
model.fit(x, y, epochs=300, verbose=0)

#4. 평가, 예측
loss = model.evaluate(x, y, verbose=0)
result = model.predict(np.array([7]), verbose=0)
print('loss       :', round(loss, 6))
print('7의 예측값 :', result)

# 학습이 찾아낸 값 확인
w, b = model.get_weights()
print('w :', w, ' b :', b)
