import sys
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import Input
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    GRU, LSTM, Conv1D, Dense, Flatten, MaxPooling1D,
)

KIND = sys.argv[1] if len(sys.argv) > 1 else 'lstm'    # lstm, gru, conv, dense
PAST, FUTURE = 48, 12                          # 지난 48시간을 보고 12시간 뒤를 맞힌다
tf.keras.utils.set_random_seed(1)

#1. 데이터
df = pd.read_csv('./data/jena/jena_climate_2009_2016.csv', index_col=0)
df.index = pd.to_datetime(df.index, format='%d.%m.%Y %H:%M:%S')
df = df[~df.index.duplicated()].sort_index()           # 두 번 적힌 행을 지운다
df = df[df.index.minute == 0].loc['2013':]             # 정각만, 최근 4년만
df['wv (m/s)'] = df['wv (m/s)'].clip(lower=0)          # 풍속 -9999는 측정 오류다
df['max. wv (m/s)'] = df['max. wv (m/s)'].clip(lower=0)
data = df.to_numpy('float32')
temp = df['T (degC)'].to_numpy('float32')

# 시간 순서대로 나눈다: 훈련 70%, 검증 15%, 평가 15%
n = len(data)
a, b = int(n * 0.7), int(n * 0.85)
mean, std = data[:a].mean(axis=0), data[:a].std(axis=0)
data = (data - mean) / std                     # 훈련 구간의 기준으로 스케일링

def make(start, end):
    last = np.arange(start + PAST - 1, end - FUTURE)   # 창의 마지막 시각
    x = np.stack([data[i - PAST + 1:i + 1] for i in last])
    return x, temp[last + FUTURE], temp[last]          # 입력, 정답, 현재 온도

x_train, y_train, _ = make(0, a)
x_val, y_val, _ = make(a, b)
x_test, y_test, now = make(b, n)
print(x_train.shape, x_val.shape, x_test.shape)

#2. 모델 구성
model = Sequential()
model.add(Input(shape=x_train.shape[1:]))
if KIND == 'lstm':
    model.add(LSTM(32))
elif KIND == 'gru':
    model.add(GRU(32))
elif KIND == 'conv':
    model.add(Conv1D(32, 5, activation='relu'))
    model.add(MaxPooling1D(2))
    model.add(Conv1D(32, 5, activation='relu'))
    model.add(Flatten())
else:
    model.add(Flatten())
    model.add(Dense(32, activation='relu'))
model.add(Dense(16, activation='relu'))
model.add(Dense(1))

#3. 컴파일, 훈련
model.compile(loss='mse', optimizer='adam')
es = EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True)
hist = model.fit(x_train, y_train, epochs=20, batch_size=128, verbose=0,
                 validation_data=(x_val, y_val), callbacks=[es]).history

#4. 평가
def rmse(p):
    return round(float(np.sqrt(np.mean((y_test - p) ** 2))), 3)

day_before = temp[np.arange(b + PAST - 1, n - FUTURE) + FUTURE - 24]
print('현재 온도를 그대로 답하기   RMSE :', rmse(now))
print('하루 전 같은 시각으로 답하기 RMSE :', rmse(day_before))
p = model.predict(x_test, verbose=0).ravel()
print(KIND, '/ 파라미터', model.count_params(), '/ epoch', len(hist['loss']),
      '/ RMSE :', rmse(p))
if KIND == 'gru':                              # 그림 11-3을 그릴 때 쓴다
    np.savez('./save/jena_plot.npz', y=y_test, p=p, now=now)
