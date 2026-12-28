import sys
import numpy as np
import tensorflow as tf
from tensorflow.keras import Input
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GRU, Concatenate, Dense
from weather import load

SINGLE = 'single' in sys.argv                  # 달력 가지를 뺀다
tf.keras.utils.set_random_seed(1)

#1. 데이터
train, val, test = load()
print(train['past'].shape, train['clock'].shape, train['temp'].shape)

#2. 모델 구성
input1 = Input(shape=train['past'].shape[1:])  # 가지 1: 지난 48시간의 날씨
h1 = GRU(32)(input1)
input2 = Input(shape=(4,))                     # 가지 2: 예보할 시각의 달력 정보
h2 = Dense(16, activation='relu')(input2)
merged = h1 if SINGLE else Concatenate()([h1, h2])     # 두 가지를 이어 붙인다
h = Dense(32, activation='relu')(merged)
output = Dense(1)(h)

keys = ['past'] if SINGLE else ['past', 'clock']
model = Model(inputs=input1 if SINGLE else [input1, input2], outputs=output)

def pick(d):
    return d['past'] if SINGLE else [d[k] for k in keys]

#3. 컴파일, 훈련
model.compile(loss='mse', optimizer='adam')
es = EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True)
model.fit(pick(train), train['temp'], epochs=20, batch_size=128, verbose=0,
          validation_data=(pick(val), val['temp']), callbacks=[es])

#4. 평가
p = model.predict(pick(test), verbose=0).ravel()
rmse = np.sqrt(np.mean((test['temp'] - p) ** 2))
print('입력 :', keys, '/ 온도 RMSE :', round(float(rmse), 3))
