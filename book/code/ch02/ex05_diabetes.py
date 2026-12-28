import sys
import numpy as np
import tensorflow as tf
from sklearn.datasets import load_diabetes
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 100
tf.keras.utils.set_random_seed(1)

#1. 데이터
x, y = load_diabetes(return_X_y=True)
print(x.shape, y.shape)

x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.75, random_state=300,
)

#2. 모델 구성
model = Sequential()
model.add(Dense(100, input_dim=10))
model.add(Dense(50))
model.add(Dense(50))
model.add(Dense(1))

#3. 컴파일, 훈련
model.compile(loss='mse', optimizer='adam')
model.fit(x_train, y_train, epochs=EPOCHS, batch_size=10, verbose=0)

#4. 평가, 예측
loss = model.evaluate(x_test, y_test, verbose=0)
y_predict = model.predict(x_test, verbose=0)

def RMSE(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

print('loss :', round(loss, 2))
print('RMSE :', round(RMSE(y_test, y_predict), 2))
print('R2   :', round(r2_score(y_test, y_predict), 4))
