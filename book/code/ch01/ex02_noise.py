import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam

tf.keras.utils.set_random_seed(1)

#1. 데이터
x = np.array([1, 2, 3, 4, 5])
y = np.array([1, 2, 4, 3, 5])    # 3과 4의 자리를 바꿨다

#2. 모델 구성
model = Sequential()
model.add(Dense(1, input_dim=1))

#3. 컴파일, 훈련
model.compile(loss='mse', optimizer=Adam(learning_rate=0.1))
model.fit(x, y, epochs=300, verbose=0)

#4. 평가, 예측
print('loss   :', round(model.evaluate(x, y, verbose=0), 4))
print('예측값 :', model.predict(x, verbose=0).flatten().round(2))
