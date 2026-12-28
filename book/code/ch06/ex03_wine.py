import sys
import tensorflow as tf
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import (
    MaxAbsScaler, MinMaxScaler, RobustScaler, StandardScaler,
)
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

SCALERS = {'minmax': MinMaxScaler, 'standard': StandardScaler,
           'maxabs': MaxAbsScaler, 'robust': RobustScaler}
NAME = sys.argv[1] if len(sys.argv) > 1 else 'none'
tf.keras.utils.set_random_seed(1)

#1. 데이터
x, y = load_wine(return_X_y=True)
x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.7, random_state=1, stratify=y,
)
if NAME in SCALERS:
    scaler = SCALERS[NAME]()
    x_train = scaler.fit_transform(x_train)    # 훈련 데이터: 기준을 정하고 바꾼다
    x_test = scaler.transform(x_test)          # 평가 데이터: 바꾸기만 한다
print(NAME, '범위 :', x_train.min().round(2), '~', x_train.max().round(2))

#2. 모델 구성
model = Sequential()
model.add(Dense(32, activation='relu', input_dim=13))
model.add(Dense(32, activation='relu'))
model.add(Dense(3, activation='softmax'))

#3. 컴파일, 훈련
model.compile(loss='sparse_categorical_crossentropy', optimizer='adam',
              metrics=['accuracy'])
hist = model.fit(x_train, y_train, epochs=30, batch_size=8, verbose=0)

#4. 평가
loss, acc = model.evaluate(x_test, y_test, verbose=0)
print('첫 epoch loss :', round(hist.history['loss'][0], 2))
print('test loss :', round(loss, 4), '/ accuracy :', round(acc, 4))
