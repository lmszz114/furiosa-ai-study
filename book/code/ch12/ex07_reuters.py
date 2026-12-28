import numpy as np
import tensorflow as tf
from tensorflow.keras import Input
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.datasets import reuters
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv1D, Dense, Dropout, Embedding, GlobalMaxPooling1D,
)
from tensorflow.keras.utils import pad_sequences

tf.keras.utils.set_random_seed(1)
WORDS, MAXLEN = 10000, 200

#1. 데이터
(x_train, y_train), (x_test, y_test) = reuters.load_data(num_words=WORDS)
count = np.bincount(y_train)
print(len(x_train), len(x_test), '/ 분류 :', len(count), '가지')
print('가장 많은 분류 :', count.argmax(), f'번 {count.max()}건',
      '/ 가장 적은 분류 :', f'{count.min()}건')
print('무조건 가장 많은 분류로 답하기 :', round(np.mean(y_test == count.argmax()), 4))
x_train = pad_sequences(x_train, maxlen=MAXLEN)
x_test = pad_sequences(x_test, maxlen=MAXLEN)

#2. 모델 구성
model = Sequential()
model.add(Input(shape=(MAXLEN,)))
model.add(Embedding(WORDS, 64))
model.add(Conv1D(128, 5, activation='relu'))
model.add(GlobalMaxPooling1D())
model.add(Dropout(0.3))
model.add(Dense(46, activation='softmax'))

#3. 컴파일, 훈련
model.compile(loss='sparse_categorical_crossentropy', optimizer='adam',
              metrics=['accuracy'])
es = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
model.fit(x_train, y_train, epochs=30, batch_size=64, verbose=0,
          validation_split=0.2, callbacks=[es])

#4. 평가
loss, acc = model.evaluate(x_test, y_test, verbose=0)
print('loss :', round(loss, 4), '/ accuracy :', round(acc, 4))
