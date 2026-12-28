from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

model = Sequential()
model.add(Dense(3, input_dim=1))
model.add(Dense(4))
model.add(Dense(3))
model.add(Dense(1))

for layer in model.layers:
    w, b = layer.get_weights()
    print(layer.name, 'w', w.shape, 'b', b.shape, '->', layer.count_params())
print('합계 :', model.count_params())
model.summary()
