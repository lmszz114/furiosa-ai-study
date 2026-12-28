import numpy as np
import tensorflow as tf
from tensorflow.keras import Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

tf.keras.utils.set_random_seed(1)
x = np.array([1, 2, 3, 4, 5], dtype='float32').reshape(-1, 1)
y = x                                          # 정답은 입력과 똑같다

def make():
    model = Sequential([Input(shape=(1,)), Dense(3), Dense(2), Dense(1)])
    return model

for trainable in (False, True):
    tf.keras.utils.set_random_seed(1)
    model = make()
    model.trainable = trainable                # compile보다 먼저 정한다
    model.compile(loss='mse', optimizer='adam')
    before = model.predict(x, verbose=0).ravel()
    model.fit(x, y, epochs=300, batch_size=1, verbose=0)
    after = model.predict(x, verbose=0).ravel()
    print('trainable =', trainable, '/ 가중치 묶음 :', len(model.weights),
          '/ 훈련 대상 :', len(model.trainable_weights))
    print('  훈련 전 :', before.round(2))
    print('  훈련 후 :', after.round(2))
