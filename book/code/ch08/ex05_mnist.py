import numpy as np
import tensorflow as tf
from tensorflow.keras import Input
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, Dense, Flatten, MaxPooling2D

tf.keras.utils.set_random_seed(1)

#1. 데이터
(x_train, y_train), (x_test, y_test) = mnist.load_data()
print(x_train.shape, y_train.shape, '/', x_train.min(), '~', x_train.max())
x_train = x_train.reshape(-1, 28, 28, 1) / 255.    # 채널을 붙이고 0~1로
x_test = x_test.reshape(-1, 28, 28, 1) / 255.
print(x_train.shape, x_test.shape)

#2. 모델 구성
model = Sequential()
model.add(Input(shape=(28, 28, 1)))
model.add(Conv2D(32, 3, activation='relu'))
model.add(MaxPooling2D())
model.add(Conv2D(64, 3, activation='relu'))
model.add(MaxPooling2D())
model.add(Flatten())
model.add(Dense(64, activation='relu'))
model.add(Dense(10, activation='softmax'))
model.summary()

#3. 컴파일, 훈련
model.compile(loss='sparse_categorical_crossentropy', optimizer='adam',
              metrics=['accuracy'])
es = EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True)
hist = model.fit(x_train, y_train, epochs=10, batch_size=128, verbose=0,
                 validation_split=0.2, callbacks=[es])
print('훈련한 epoch :', len(hist.history['loss']))

#4. 평가, 예측
loss, acc = model.evaluate(x_test, y_test, verbose=0)
print('loss :', round(loss, 4), '/ accuracy :', round(acc, 4))
y_predict = np.argmax(model.predict(x_test, verbose=0), axis=1)
print('틀린 개수 :', np.sum(y_predict != y_test), '/', len(y_test))
