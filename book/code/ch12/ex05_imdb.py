import sys
import time
import numpy as np
import tensorflow as tf
from tensorflow.keras import Input
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.datasets import imdb
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    GRU, LSTM, Conv1D, Dense, Dropout, Embedding, GlobalAveragePooling1D,
    GlobalMaxPooling1D,
)
from tensorflow.keras.utils import pad_sequences

KIND = sys.argv[1] if len(sys.argv) > 1 else 'gap'     # gap, conv, lstm, gru
WORDS, MAXLEN = 10000, 200
tf.keras.utils.set_random_seed(1)

#1. 데이터
(x_train, y_train), (x_test, y_test) = imdb.load_data(num_words=WORDS)
if KIND == 'gap':
    n = [len(s) for s in x_train]
    print(len(x_train), len(x_test), '/ 길이 평균 :',
          round(np.mean(n)), '최대 :', max(n))
    print('첫 리뷰 :', x_train[0][:10], '... 정답 :', y_train[0])
x_train = pad_sequences(x_train, maxlen=MAXLEN)
x_test = pad_sequences(x_test, maxlen=MAXLEN)

#2. 모델 구성
model = Sequential()
model.add(Input(shape=(MAXLEN,)))
model.add(Embedding(WORDS, 32))
if KIND == 'gap':
    model.add(GlobalAveragePooling1D())        # 단어 벡터의 평균
elif KIND == 'conv':
    model.add(Conv1D(64, 5, activation='relu'))
    model.add(GlobalMaxPooling1D())
elif KIND == 'lstm':
    model.add(LSTM(32))
else:
    model.add(GRU(32))
model.add(Dropout(0.3))
model.add(Dense(1, activation='sigmoid'))

#3. 컴파일, 훈련
model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
es = EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True)
start = time.time()
hist = model.fit(x_train, y_train, epochs=20, batch_size=128, verbose=0,
                 validation_split=0.2, callbacks=[es]).history
spent = (time.time() - start) / len(hist['loss'])

#4. 평가
loss, acc = model.evaluate(x_test, y_test, verbose=0)
print(KIND, '/ epoch', len(hist['loss']), '/ epoch당', round(spent, 1), '초',
      '/ loss', round(loss, 4), '/ accuracy', round(acc, 4))
if KIND == 'gap':
    model.save('./save/imdb.keras')
