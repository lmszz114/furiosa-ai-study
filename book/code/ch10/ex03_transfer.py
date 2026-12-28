import numpy as np
import tensorflow as tf
from tensorflow.keras import Input
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Dense, Dropout, GlobalAveragePooling2D, Rescaling,
)

tf.keras.utils.set_random_seed(1)

#1. 데이터
f = np.load('./save/flowers_96.npz')
x_train, y_train, x_test, y_test = [
    f[k] for k in ('x_train', 'y_train', 'x_test', 'y_test')
]
order = np.random.default_rng(1).permutation(len(x_train))
x_train, y_train = x_train[order], y_train[order]

#2. 모델 구성
base = MobileNetV2(weights='imagenet', include_top=False, input_shape=(96, 96, 3))
base.trainable = False
model = Sequential()
model.add(Input(shape=(96, 96, 3)))
model.add(Rescaling(1 / 127.5, offset=-1))     # MobileNetV2는 -1~1을 기대한다
model.add(base)
model.add(GlobalAveragePooling2D())
model.add(Dropout(0.3))
model.add(Dense(5, activation='softmax'))
print('전체 파라미터 :', f'{model.count_params():,}', '/ 훈련 대상 :',
      f'{sum(int(np.prod(w.shape)) for w in model.trainable_weights):,}')

#3. 컴파일, 훈련
model.compile(loss='sparse_categorical_crossentropy', optimizer='adam',
              metrics=['accuracy'])
es = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
hist = model.fit(x_train, y_train, epochs=15, batch_size=32, verbose=0,
                 validation_split=0.2, callbacks=[es]).history
print('검증 정확도 :', [round(v, 3) for v in hist['val_accuracy'][:5]], '...')
model.save('./save/flowers_mobilenet.keras')

#4. 평가
loss, acc = model.evaluate(x_test, y_test, verbose=0)
print('평가 loss :', round(loss, 4), '/ accuracy :', round(acc, 4))
