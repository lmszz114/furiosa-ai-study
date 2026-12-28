from tensorflow.keras import Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D

model = Sequential()
model.add(Input(shape=(5, 5, 1)))              # 높이, 너비, 채널
model.add(Conv2D(10, (2, 2)))                  # 필터 10개, 커널 2x2
model.add(Conv2D(5, (2, 2)))
model.summary()
