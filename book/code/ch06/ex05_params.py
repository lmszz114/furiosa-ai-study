from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input

model = Sequential()
model.add(Input(shape=(13,)))
model.add(Dense(32, activation='relu'))
model.add(Dropout(0.3))
model.add(Dense(16, use_bias=False))
model.add(Dense(3, activation='softmax'))

for layer in model.layers:
    print(type(layer).__name__, layer.count_params())
print('합계 :', model.count_params(), '/ 크기 :', model.count_params() * 4, '바이트')
