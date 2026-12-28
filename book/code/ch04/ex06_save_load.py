import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense

tf.keras.utils.set_random_seed(1)
os.makedirs('./save', exist_ok=True)

#1. 데이터
x = np.arange(1, 11)
y = 2 * x + 1

#2. 모델 구성
def build():
    model = Sequential()
    model.add(Dense(16, activation='relu', input_dim=1))
    model.add(Dense(1))
    return model

model = build()
model.compile(loss='mse', optimizer='adam')
model.save('./save/before.keras')                  # 훈련 전에 저장

#3. 훈련
model.fit(x, y, epochs=300, batch_size=2, verbose=0)
model.save('./save/after.keras')                   # 훈련 뒤에 저장
model.save_weights('./save/after.weights.h5')      # 가중치만 저장

#4. 불러와서 비교 (정답은 21)
q = np.array([10])
print('훈련한 모델    :', model.predict(q, verbose=0)[0, 0])
print('before.keras   :', load_model('./save/before.keras').predict(q, verbose=0)[0, 0])
print('after.keras    :', load_model('./save/after.keras').predict(q, verbose=0)[0, 0])

new_model = build()                                # 구조를 먼저 만들고
new_model.load_weights('./save/after.weights.h5')  # 가중치를 채운다
print('load_weights   :', new_model.predict(q, verbose=0)[0, 0])
