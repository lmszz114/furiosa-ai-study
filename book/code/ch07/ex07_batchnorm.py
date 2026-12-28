import sys
import tensorflow as tf
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Activation, BatchNormalization, Dense, Input

USE_BN = 'bn' in sys.argv
tf.keras.utils.set_random_seed(1)

#1. 데이터
x, y = load_digits(return_X_y=True)
x = x / 16.                                  # 픽셀 값이 0~16이다
x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.8, random_state=32, stratify=y,
)

#2. 모델 구성
model = Sequential()
model.add(Input(shape=(64,)))
for _ in range(6):
    model.add(Dense(32))                     # 활성화 함수 없이 계산만 하고
    if USE_BN:
        model.add(BatchNormalization())      # 정규화한 다음
    model.add(Activation('sigmoid'))         # 활성화 함수에 넣는다
model.add(Dense(10, activation='softmax'))

#3. 컴파일, 훈련
model.compile(loss='sparse_categorical_crossentropy', optimizer='adam',
              metrics=['accuracy'])
hist = model.fit(x_train, y_train, epochs=30, batch_size=32, verbose=0)

#4. 평가
print('배치 정규화 :', USE_BN)
print('훈련 정확도 (10번, 30번) :',
      [round(hist.history['accuracy'][i], 3) for i in (9, 29)])
print('test accuracy :', round(model.evaluate(x_test, y_test, verbose=0)[1], 4))
