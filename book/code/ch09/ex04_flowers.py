import sys
import numpy as np
import tensorflow as tf
from tensorflow.keras import Input
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, Dense, Dropout, Flatten, MaxPooling2D,
    RandomFlip, RandomRotation, RandomTranslation, RandomZoom, Rescaling,
)

AUGMENT = 'aug' in sys.argv                    # 증강을 쓸지 여부
tf.keras.utils.set_random_seed(1)

#1. 데이터
f = np.load('./save/flowers_64.npz')
x_train, y_train, x_test, y_test = [
    f[k] for k in ('x_train', 'y_train', 'x_test', 'y_test')
]
rng = np.random.default_rng(1)
order = rng.permutation(len(x_train))          # 검증 데이터를 나누기 전에 섞는다
x_train, y_train = x_train[order], y_train[order]

#2. 모델 구성
model = Sequential()
model.add(Input(shape=(64, 64, 3)))
if AUGMENT:
    model.add(RandomFlip('horizontal'))
    model.add(RandomRotation(0.1))
    model.add(RandomTranslation(0.1, 0.1))
    model.add(RandomZoom(0.2))
model.add(Rescaling(1 / 255.))                 # 0~255를 0~1로
for filters in (16, 32, 64):
    model.add(Conv2D(filters, 3, padding='same', activation='relu'))
    model.add(MaxPooling2D())
model.add(Flatten())
model.add(Dropout(0.3))
model.add(Dense(64, activation='relu'))
model.add(Dense(5, activation='softmax'))

#3. 컴파일, 훈련
model.compile(loss='sparse_categorical_crossentropy', optimizer='adam',
              metrics=['accuracy'])
es = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
hist = model.fit(x_train, y_train, epochs=60, batch_size=32, verbose=0,
                 validation_split=0.2, callbacks=[es]).history
model.save('./save/flowers.keras')

#4. 평가
best = int(np.argmin(hist['val_loss']))
print('증강 :', AUGMENT, '/ 멈춘 epoch :', len(hist['loss']),
      '/ 가장 좋은 epoch :', best + 1)
print('훈련 정확도 :', round(hist['accuracy'][-1], 3),
      '/ 검증 정확도 :', round(hist['val_accuracy'][-1], 3), '(마지막 epoch)')
loss, acc = model.evaluate(x_test, y_test, verbose=0)
print('평가 loss :', round(loss, 4), '/ accuracy :', round(acc, 4))
