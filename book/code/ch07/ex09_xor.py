import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.optimizers import Adam

x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([0, 1, 1, 0])

models = {
    '은닉층 없음': [],
    '은닉층, 활성화 함수 없음': [Dense(10)],
    '은닉층, ReLU': [Dense(10, activation='relu')],
}
for name, hidden in models.items():
    tf.keras.utils.set_random_seed(1)
    model = Sequential([Input(shape=(2,)), *hidden, Dense(1, activation='sigmoid')])
    model.compile(loss='binary_crossentropy', optimizer=Adam(learning_rate=0.05))
    model.fit(x, y, epochs=300, batch_size=4, verbose=0)
    loss = model.evaluate(x, y, verbose=0)
    print(name, '/ loss :', round(loss, 4), '/ 예측 :',
          model.predict(x, verbose=0).reshape(-1).round(2))
