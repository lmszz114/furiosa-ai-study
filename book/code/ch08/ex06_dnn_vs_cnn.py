import sys
import numpy as np
import tensorflow as tf
from tensorflow.keras import Input
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.datasets import fashion_mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, Dense, Dropout, Flatten, GlobalAveragePooling2D, MaxPooling2D,
)

KIND = sys.argv[1] if len(sys.argv) > 1 else 'cnn'    # dnn, cnn, gap
tf.keras.utils.set_random_seed(1)

#1. 데이터
(x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()
x_train = x_train.reshape(-1, 28, 28, 1) / 255.
x_test = x_test.reshape(-1, 28, 28, 1) / 255.

#2. 모델 구성
model = Sequential()
model.add(Input(shape=(28, 28, 1)))
if KIND == 'dnn':
    model.add(Flatten())                       # 처음부터 한 줄로 편다
    model.add(Dense(256, activation='relu'))
else:
    model.add(Conv2D(32, 3, padding='same', activation='relu'))
    model.add(MaxPooling2D())
    model.add(Conv2D(64, 3, padding='same', activation='relu'))
    model.add(MaxPooling2D())
    model.add(Conv2D(128, 3, padding='same', activation='relu'))
    model.add(GlobalAveragePooling2D() if KIND == 'gap' else Flatten())
model.add(Dropout(0.3))
model.add(Dense(64, activation='relu'))
model.add(Dense(10, activation='softmax'))

#3. 컴파일, 훈련
model.compile(loss='sparse_categorical_crossentropy', optimizer='adam',
              metrics=['accuracy'])
es = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
model.fit(x_train, y_train, epochs=15, batch_size=128, verbose=0,
          validation_split=0.2, callbacks=[es])

#4. 평가
def score(x):
    return round(model.evaluate(x, y_test, verbose=0)[1], 4)

moved = np.roll(x_test, 3, axis=2)             # 그림을 오른쪽으로 3칸 옮긴다
print(KIND, '/ 파라미터 :', model.count_params())
print('원본 :', score(x_test), '/ 3칸 옮긴 그림 :', score(moved))
