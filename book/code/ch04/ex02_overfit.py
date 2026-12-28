import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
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
hist = model.fit(x_train, y_train, epochs=100, batch_size=16, verbose=0,
                 validation_split=0.2)

loss, val_loss = hist.history['loss'], hist.history['val_loss']
best = int(np.argmin(val_loss))
print('가장 좋은 epoch :', best + 1)
print('그때 loss / val_loss   :', round(loss[best]), '/', round(val_loss[best]))
print('마지막 loss / val_loss :', round(loss[-1]), '/', round(val_loss[-1]))
print('test loss :', round(model.evaluate(x_test, y_test, verbose=0)))

#5. 시각화
plt.plot(loss[5:], color='red', label='loss')        # 처음 5번은 값이 너무 커서 뺀다
plt.plot(val_loss[5:], color='blue', label='val_loss')
plt.xlabel('epoch')
plt.legend()
plt.grid()
plt.show()
