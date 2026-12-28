import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Dropout

tf.keras.utils.set_random_seed(1)

drop = Dropout(0.5)
x = np.ones((1, 8), dtype='float32')

print('훈련 1 :', drop(x, training=True).numpy())
print('훈련 2 :', drop(x, training=True).numpy())
print('예측   :', drop(x, training=False).numpy())
