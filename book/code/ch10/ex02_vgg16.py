from tensorflow.keras import Input
from tensorflow.keras.applications import VGG16
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten

full = VGG16(weights=None)                     # 구조만 확인하므로 가중치는 받지 않는다
print('include_top=True  :', full.input_shape, '->', full.output_shape,
      f'{full.count_params():,}')

base = VGG16(weights='imagenet', include_top=False, input_shape=(96, 96, 3))
print('include_top=False :', base.input_shape, '->', base.output_shape,
      f'{base.count_params():,}')

base.trainable = False                         # 특징 추출기를 동결한다
model = Sequential([
    Input(shape=(96, 96, 3)), base, Flatten(),
    Dense(100, activation='relu'), Dense(5, activation='softmax'),
])
print('전체 가중치 묶음 :', len(model.weights),
      '/ 훈련 대상 :', len(model.trainable_weights))
for layer in model.layers:
    print(f'{layer.name:<8} trainable={layer.trainable}')
