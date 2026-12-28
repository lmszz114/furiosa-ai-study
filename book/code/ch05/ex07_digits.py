import numpy as np
import tensorflow as tf
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

tf.keras.utils.set_random_seed(1)

#1. 데이터
x, y = load_digits(return_X_y=True)
print(x.shape, y.shape, '라벨 :', np.unique(y))
x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.8, random_state=32, stratify=y,
)

#2. 모델 구성
model = Sequential()
model.add(Dense(128, activation='relu', input_dim=64))
model.add(Dense(64, activation='relu'))
model.add(Dense(10, activation='softmax'))

#3. 컴파일, 훈련 (원-핫 인코딩을 하지 않았다)
model.compile(loss='sparse_categorical_crossentropy', optimizer='adam',
              metrics=['accuracy'])
es = EarlyStopping(monitor='val_loss', mode='min', patience=10,
                   restore_best_weights=True)
model.fit(x_train, y_train, epochs=100, batch_size=32, verbose=0,
          validation_split=0.2, callbacks=[es])

#4. 평가, 예측
loss, acc = model.evaluate(x_test, y_test, verbose=0)
print('loss :', round(loss, 4), '/ accuracy :', round(acc, 4))
y_predict = np.argmax(model.predict(x_test, verbose=0), axis=1)
wrong = np.where(y_predict != y_test)[0]
print('틀린 개수 :', len(wrong), '/', len(y_test))
print('정답 -> 판정 :', [f'{y_test[i]}->{y_predict[i]}' for i in wrong[:6]])
