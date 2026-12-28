import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Dense, Embedding, GlobalAveragePooling1D, TextVectorization,
)

tf.keras.utils.set_random_seed(1)

#1. 데이터
docs = ['정말 재미있다', '다시 보고 싶다', '배우 연기가 훌륭하다', '감동적인 영화다',
        '친구에게 추천하고 싶다', '시간 가는 줄 몰랐다',
        '너무 지루하다', '돈이 아깝다', '이야기가 엉성하다', '중간에 나왔다',
        '다시는 안 본다', '연기가 어색하다']
y = np.array([1] * 6 + [0] * 6)

vec = TextVectorization(output_sequence_length=5)
vec.adapt(docs)
x = vec(docs).numpy()
print(x.shape, '/ 단어장 크기 :', vec.vocabulary_size())

#2. 모델 구성
model = Sequential([
    Embedding(vec.vocabulary_size(), 8, mask_zero=True),   # 0번은 무시한다
    GlobalAveragePooling1D(),
    Dense(1, activation='sigmoid'),
])

#3. 컴파일, 훈련
model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
model.fit(x, y, epochs=300, verbose=0)

#4. 평가, 예측
print('훈련 정확도 :', model.evaluate(x, y, verbose=0)[1])
new = ['연기가 훌륭하다', '너무 엉성하다', '정말 지루하다', '최고의 작품이다']
for doc, tokens, p in zip(new, vec(new).numpy(), model.predict(vec(new), verbose=0)):
    print(f'{p[0]:.3f}', tokens, doc)
