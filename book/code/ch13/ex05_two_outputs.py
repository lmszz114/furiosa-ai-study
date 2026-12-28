import sys
import numpy as np
import tensorflow as tf
from tensorflow.keras import Input
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GRU, Concatenate, Dense
from weather import load

WEIGHTS = [1.0, 0.1] if 'weighted' in sys.argv else [1.0, 1.0]
tf.keras.utils.set_random_seed(1)

#1. 데이터
train, val, test = load()
x_train, x_val, x_test = [[d['past'], d['clock']] for d in (train, val, test)]
y_train, y_val, y_test = [[d['temp'], d['humid']] for d in (train, val, test)]

#2. 모델 구성
input1 = Input(shape=x_train[0].shape[1:])
input2 = Input(shape=(4,))
h = Concatenate()([GRU(32)(input1), Dense(16, activation='relu')(input2)])
body = Dense(32, activation='relu')(h)         # 여기까지 함께 쓴다

b1 = Dense(16, activation='relu')(body)        # 갈래 1: 온도
temp = Dense(1, name='temp')(b1)
b2 = Dense(16, activation='relu')(body)        # 갈래 2: 습도
humid = Dense(1, name='humid')(b2)
model = Model(inputs=[input1, input2], outputs=[temp, humid])

#3. 컴파일, 훈련
model.compile(loss=['mse', 'mse'], loss_weights=WEIGHTS, optimizer='adam')
es = EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True)
model.fit(x_train, y_train, epochs=20, batch_size=128, verbose=0,
          validation_data=(x_val, y_val), callbacks=[es])

#4. 평가
result = model.evaluate(x_test, y_test, verbose=0)
print('evaluate :', [round(v, 2) for v in result])
p1, p2 = model.predict(x_test, verbose=0)      # 출력이 두 개다
for name, y, p in [('온도', y_test[0], p1), ('습도', y_test[1], p2)]:
    print(name, 'RMSE :', round(float(np.sqrt(np.mean((y - p.ravel()) ** 2))), 3))
print('loss 가중치 :', WEIGHTS)
