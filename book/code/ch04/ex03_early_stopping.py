import time
import tensorflow as tf
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam

tf.keras.utils.set_random_seed(1)

#1. 데이터
x, y = load_diabetes(return_X_y=True)
x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.75, random_state=300,
)

#2. 모델 구성
model = Sequential()
model.add(Dense(128, activation='relu', input_dim=10))
model.add(Dense(128, activation='relu'))
model.add(Dense(128, activation='relu'))
model.add(Dense(1))

#3. 컴파일, 훈련
model.compile(loss='mse', optimizer=Adam(learning_rate=0.005))
es = EarlyStopping(
    monitor='val_loss',           # 지켜볼 값
    mode='min',                   # 작을수록 좋다
    patience=20,                  # 20번까지 기다린다
    restore_best_weights=True,    # 가장 좋았던 가중치로 되돌린다
)
start = time.time()
hist = model.fit(x_train, y_train, epochs=100, batch_size=16, verbose=0,
                 validation_split=0.2, callbacks=[es])
print('걸린 시간 :', round(time.time() - start, 1), '초')

#4. 평가
val_loss = hist.history['val_loss']
print('멈춘 epoch      :', len(val_loss))
print('가장 좋은 epoch :', val_loss.index(min(val_loss)) + 1)
print('test loss       :', round(model.evaluate(x_test, y_test, verbose=0)))
