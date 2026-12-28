import sys
import numpy as np
import tensorflow as tf
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam

RATE = float(sys.argv[1]) if len(sys.argv) > 1 else 0.3
tf.keras.utils.set_random_seed(1)

#1. 데이터
x, y = load_diabetes(return_X_y=True)
x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.75, random_state=300,
)

#2. 모델 구성
model = Sequential()
model.add(Dense(128, activation='relu', input_dim=10))
model.add(Dropout(RATE))
model.add(Dense(128, activation='relu'))
model.add(Dropout(RATE))
model.add(Dense(128, activation='relu'))
model.add(Dropout(RATE))
model.add(Dense(1))

#3. 컴파일, 훈련
model.compile(loss='mse', optimizer=Adam(learning_rate=0.005))
hist = model.fit(x_train, y_train, epochs=100, batch_size=16, verbose=0,
                 validation_split=0.2)

#4. 평가
val_loss = hist.history['val_loss']
print('train loss         :', round(model.evaluate(x_train, y_train, verbose=0)))
print('val_loss 최소/최종 :', round(min(val_loss)), '/', round(val_loss[-1]))
print('test loss          :', round(model.evaluate(x_test, y_test, verbose=0)))
