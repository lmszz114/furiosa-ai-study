from tensorflow.keras import Input
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.layers import Dense

seq = Sequential([Input(shape=(8,)), Dense(16, activation='relu'), Dense(1)])

inputs = Input(shape=(8,))                     # 입력을 변수로 만든다
h = Dense(16, activation='relu')(inputs)       # 층을 함수처럼 부른다
outputs = Dense(1)(h)
fun = Model(inputs=inputs, outputs=outputs)    # 시작과 끝을 알려 준다

print('Sequential :', seq.count_params(), '/ 함수형 :', fun.count_params())
