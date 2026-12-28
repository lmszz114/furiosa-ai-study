import math
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

x = np.array([1, 2, 3, 4, 5, 6])
y = np.array([1, 2, 3, 5, 4, 6])
epochs = 20

for batch_size in [6, 2, 1]:
    tf.keras.utils.set_random_seed(1)    # 매번 같은 가중치에서 출발한다

    model = Sequential()
    model.add(Dense(10, input_dim=1))
    model.add(Dense(10))
    model.add(Dense(1))
    model.compile(loss='mse', optimizer='adam')
    model.fit(x, y, epochs=epochs, batch_size=batch_size, verbose=0)

    updates = math.ceil(len(x) / batch_size) * epochs
    loss = model.evaluate(x, y, verbose=0)
    print(f'batch_size={batch_size}  갱신 {updates:3d}번  loss={loss:.4f}')
