"""따릉이 훈련 데이터의 빈 값을 처리하는 방법 비교 (표 3-5): 시드 세 개의 평균"""
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

raw = pd.read_csv('./data/ddarung/train.csv', index_col=0)
train, test = train_test_split(raw, train_size=0.8, random_state=484)
test = test.dropna()                       # 채점은 빈 값이 없는 같은 행으로
methods = {
    'dropna': train.dropna(),
    'zero': train.fillna(0),
    'mean': train.fillna(train.mean()),
    'median': train.fillna(train.median()),
}
for name, t in methods.items():
    scores = []
    for seed in (1, 2, 3):
        tf.keras.utils.set_random_seed(seed)
        model = Sequential([tf.keras.Input((9,)), Dense(64, activation='relu'), Dense(64, activation='relu'), Dense(1)])
        model.compile(loss='mse', optimizer='adam')
        model.fit(t.drop(columns='count'), t['count'], epochs=60, batch_size=32, verbose=0)
        scores.append(np.sqrt(mean_squared_error(test['count'], model.predict(test.drop(columns='count'), verbose=0))))
    print(name, len(t), round(np.mean(scores), 2), [round(float(v), 1) for v in scores])
