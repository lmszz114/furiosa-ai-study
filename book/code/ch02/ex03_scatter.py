import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

tf.keras.utils.set_random_seed(1)

#1. 데이터
x = np.arange(1, 21)
y = np.array([1, 2, 4, 3, 5, 7, 9, 3, 8, 12,
              13, 8, 14, 15, 16, 9, 6, 17, 23, 20])

#2. 모델 구성
model = Sequential()
model.add(Dense(10, input_dim=1))
model.add(Dense(10))
model.add(Dense(1))

#3. 컴파일, 훈련
model.compile(loss='mse', optimizer='adam')
model.fit(x, y, epochs=100, batch_size=5, verbose=0)

#4. 평가, 예측
print('loss :', round(model.evaluate(x, y, verbose=0), 2))
result = model.predict(x, verbose=0)

#5. 시각화
plt.scatter(x, y)                   # 실제 데이터는 점으로
plt.plot(x, result, color='red')    # 예측값은 선으로
plt.show()
