import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    RandomFlip, RandomRotation, RandomTranslation, RandomZoom,
)

tf.keras.utils.set_random_seed(1)

augment = Sequential([
    RandomFlip('horizontal'),                  # 좌우 뒤집기
    RandomRotation(0.1),                       # 최대 한 바퀴의 10%(36도) 회전
    RandomTranslation(0.1, 0.1),               # 상하좌우 10% 이동
    RandomZoom(0.2),                           # 20% 확대, 축소
])

x = np.load('./save/flowers_64.npz')['x_train'][:1].astype('float32')
copies = np.repeat(x, 4, axis=0)               # 같은 사진 네 장
print('복사만 했을 때 서로 다른 사진 :', len(np.unique(copies, axis=0)), '장')

out = np.array(augment(copies, training=True))
print('증강했을 때 서로 다른 사진    :', len(np.unique(out, axis=0)), '장', out.shape)

same = np.array(augment(copies, training=False))
print('예측할 때는 원본 그대로인가   :', np.array_equal(same, copies))
