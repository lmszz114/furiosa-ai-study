import numpy as np
from tensorflow.keras.layers import Conv2D, MaxPooling2D

x = np.zeros((1, 28, 28, 1), dtype='float32')

print('기본값           ', Conv2D(10, 3)(x).shape)
print("padding='same'   ", Conv2D(10, 3, padding='same')(x).shape)
print('strides=2        ', Conv2D(10, 3, strides=2)(x).shape)
print('same + strides=2 ', Conv2D(10, 3, strides=2, padding='same')(x).shape)
print('MaxPooling2D     ', MaxPooling2D()(x).shape)

a = np.array([[1, 3, 2, 0],
              [4, 2, 1, 1],
              [0, 1, 5, 6],
              [2, 1, 7, 8]], dtype='float32').reshape(1, 4, 4, 1)
print(np.array(MaxPooling2D()(a)).reshape(2, 2))
