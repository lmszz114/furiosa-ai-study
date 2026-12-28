import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

tf.keras.utils.set_random_seed(1)

#1. 데이터
x, y = load_iris(return_X_y=True)
print(x.shape, y.shape, np.unique(y, return_counts=True))

y = pd.get_dummies(y, dtype=int).values
print('원-핫 뒤 :', y.shape)

x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.8, random_state=32, stratify=y,
)

#2. 모델 구성
model = Sequential()
model.add(Dense(32, activation='relu', input_dim=4))
model.add(Dense(32, activation='relu'))
model.add(Dense(3, activation='softmax'))       # 클래스가 3개이므로 노드도 3개

#3. 컴파일, 훈련
model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
model.fit(x_train, y_train, epochs=50, batch_size=8, verbose=0)

#4. 평가, 예측
loss, acc = model.evaluate(x_test, y_test, verbose=0)
print('loss :', round(loss, 4), '/ accuracy :', round(acc, 4))

prob = model.predict(x_test, verbose=0)
print(prob[:3].round(3))
y_predict = np.argmax(prob, axis=1)             # 확률이 가장 큰 위치
y_answer = np.argmax(y_test, axis=1)            # 원-핫도 원래 번호로 되돌린다
print('판정 :', y_predict[:8])
print('정답 :', y_answer[:8])
print('accuracy_score :', round(accuracy_score(y_answer, y_predict), 4))
