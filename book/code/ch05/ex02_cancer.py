import numpy as np
import tensorflow as tf
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

tf.keras.utils.set_random_seed(1)

#1. 데이터
data = load_breast_cancer()
x, y = data.data, data.target
print(x.shape, y.shape)
print(data.target_names, np.unique(y, return_counts=True))

x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.7, random_state=32,
    stratify=y,                    # 두 클래스의 비율을 유지하며 나눈다
)

#2. 모델 구성
model = Sequential()
model.add(Dense(64, activation='relu', input_dim=30))
model.add(Dense(32, activation='relu'))
model.add(Dense(1, activation='sigmoid'))

#3. 컴파일, 훈련
model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
es = EarlyStopping(monitor='val_loss', mode='min', patience=20,
                   restore_best_weights=True)
model.fit(x_train, y_train, epochs=200, batch_size=16, verbose=0,
          validation_split=0.2, callbacks=[es])

#4. 평가, 예측
loss, acc = model.evaluate(x_test, y_test, verbose=0)
print('loss :', round(loss, 4), '/ accuracy :', round(acc, 4))

prob = model.predict(x_test, verbose=0).reshape(-1)
y_predict = (prob >= 0.5).astype(int)      # 확률을 0 또는 1로 바꾼다
print('확률 :', prob[:4].round(3))
print('판정 :', y_predict[:4], '정답 :', y_test[:4])
print('accuracy_score :', round(accuracy_score(y_test, y_predict), 4))
print(confusion_matrix(y_test, y_predict))
