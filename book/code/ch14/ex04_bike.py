import time
import pandas as pd
import tensorflow as tf
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from tensorflow.keras import Input
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Dense
from tensorflow.keras.models import Sequential
from xgboost import XGBRegressor

tf.keras.utils.set_random_seed(1)

#1. 데이터
df = pd.read_csv('./data/bike/train.csv')
date = pd.to_datetime(df['datetime'])
df['hour'], df['weekday'] = date.dt.hour, date.dt.day_of_week
df['month'], df['year'] = date.dt.month, date.dt.year
x = df.drop(columns=['datetime', 'casual', 'registered', 'count'])
y = df['count']
x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.75, random_state=1)
print(x_train.shape, x_test.shape)

#2. 트리 모델: 스케일링 없이 그대로 넣는다
for Model in (DecisionTreeRegressor, RandomForestRegressor,
              GradientBoostingRegressor, XGBRegressor):
    start = time.time()
    model = Model(random_state=1).fit(x_train, y_train)
    r2, spent = model.score(x_test, y_test), time.time() - start
    print(f'{Model.__name__:<26} R2 {r2:.4f} / {spent:5.1f}초')

#3. 딥러닝: 스케일링이 필요하다
scaler = StandardScaler().fit(x_train)
dnn = Sequential([
    Input(shape=(x.shape[1],)),
    Dense(128, activation='relu'),
    Dense(64, activation='relu'),
    Dense(32, activation='relu'),
    Dense(1),
])
dnn.compile(loss='mse', optimizer='adam')
start = time.time()
es = EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True)
hist = dnn.fit(scaler.transform(x_train), y_train, epochs=300, batch_size=32,
               validation_split=0.2, callbacks=[es], verbose=0)
p = dnn.predict(scaler.transform(x_test), verbose=0).ravel()
r2, spent = r2_score(y_test, p), time.time() - start
print(f'{"Dense":<26} R2 {r2:.4f} / {spent:5.1f}초 / epoch {len(hist.epoch)}')
