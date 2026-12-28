import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

tf.keras.utils.set_random_seed(1)

#1. 데이터
x = np.arange(1, 17)
y = np.arange(1, 17)

x_train, x_rest, y_train, y_rest = train_test_split(
    x, y, train_size=0.5, random_state=1111)
x_val, x_test, y_val, y_test = train_test_split(
    x_rest, y_rest, train_size=0.5, random_state=1111)
print(x_train.shape, x_val.shape, x_test.shape)

#2. 모델 구성
model = Sequential()
model.add(Dense(10, input_dim=1))
model.add(Dense(1))

#3. 컴파일, 훈련
model.compile(loss='mse', optimizer='adam')
hist = model.fit(x_train, y_train, epochs=3, batch_size=2, verbose=2,
                 validation_data=(x_val, y_val))

print(type(hist.history), list(hist.history.keys()))
print([round(v, 2) for v in hist.history['val_loss']])
