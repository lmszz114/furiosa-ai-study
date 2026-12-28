import sys
import time
import tensorflow as tf
from tensorflow.keras import Input
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    LSTM, Conv1D, Conv2D, Dense, Flatten, GlobalAveragePooling1D, MaxPooling2D, Reshape,
)

KIND = sys.argv[1] if len(sys.argv) > 1 else 'cnn'
tf.keras.utils.set_random_seed(1)

#1. 데이터 (비교용으로 훈련 데이터 1만 장만 쓴다)
(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train, y_train = x_train[:10000] / 255., y_train[:10000]
x_test = x_test / 255.

#2. 모델 구성: 입력은 모두 (28, 28)이고 모델 안에서 모양을 바꾼다
model = Sequential([Input(shape=(28, 28))])
if KIND == 'dnn':
    layers = [Flatten(), Dense(64, activation='relu')]
elif KIND == 'cnn':
    layers = [Reshape((28, 28, 1)), Conv2D(32, 3, activation='relu'), MaxPooling2D(),
              Conv2D(32, 3, activation='relu'), MaxPooling2D(), Flatten()]
elif KIND == 'lstm_row':                       # 한 행을 한 시점으로: 28번 읽는다
    layers = [LSTM(64)]
elif KIND == 'lstm_pixel':                     # 픽셀 하나를 한 시점으로: 784번 읽는다
    layers = [Reshape((784, 1)), LSTM(64)]
elif KIND == 'conv1d_pixel':
    layers = [Reshape((784, 1)), Conv1D(64, 3, activation='relu'),
              Conv1D(64, 3, activation='relu'), GlobalAveragePooling1D()]
else:                                          # cnn_lstm: 특징 맵을 시계열로 읽는다
    layers = [Reshape((28, 28, 1)), Conv2D(32, 3, activation='relu'), MaxPooling2D(),
              Reshape((13 * 13, 32)), LSTM(64)]
for layer in layers:
    model.add(layer)
model.add(Dense(10, activation='softmax'))

#3. 컴파일, 훈련
model.compile(loss='sparse_categorical_crossentropy', optimizer='adam',
              metrics=['accuracy'])
start = time.time()
model.fit(x_train, y_train, epochs=5, batch_size=64, verbose=0)
spent = (time.time() - start) / 5

#4. 평가
acc = model.evaluate(x_test, y_test, verbose=0)[1]
print(f'{KIND:<13} 파라미터 {model.count_params():>6,}',
      f'/ epoch당 {spent:5.1f}초 / 정확도 {acc:.4f}')
