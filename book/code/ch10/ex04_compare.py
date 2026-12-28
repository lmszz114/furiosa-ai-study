import numpy as np
import tensorflow as tf
from tensorflow.keras import Input
from tensorflow.keras.applications import (
    efficientnet, mobilenet_v2, resnet50, vgg16,
)
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

f = np.load('./save/flowers_96.npz')
x_train, y_train, x_test, y_test = [
    f[k] for k in ('x_train', 'y_train', 'x_test', 'y_test')
]
order = np.random.default_rng(1).permutation(len(x_train))
x_train, y_train = x_train[order], y_train[order]

def head_score(a_train, a_test):
    """뽑아 둔 특징으로 분류기만 훈련한다"""
    tf.keras.utils.set_random_seed(1)
    model = Sequential([Input(shape=a_train.shape[1:]), Dropout(0.3),
                        Dense(5, activation='softmax')])
    model.compile(loss='sparse_categorical_crossentropy', optimizer='adam',
                  metrics=['accuracy'])
    es = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    model.fit(a_train, y_train, epochs=50, batch_size=32, verbose=0,
              validation_split=0.2, callbacks=[es])
    return model.evaluate(a_test, y_test, verbose=0)[1]

models = [
    ('VGG16', vgg16.VGG16, vgg16.preprocess_input),
    ('ResNet50', resnet50.ResNet50, resnet50.preprocess_input),
    ('MobileNetV2', mobilenet_v2.MobileNetV2, mobilenet_v2.preprocess_input),
    ('EfficientNetB0', efficientnet.EfficientNetB0, efficientnet.preprocess_input),
]
print(f'{"모델":<14} {"파라미터":>10} {"전용 전처리":>8} {"/255만":>8}')
for name, make, preprocess in models:
    base = make(weights='imagenet', include_top=False, pooling='avg',
                input_shape=(96, 96, 3))
    scores = []
    for pre in (preprocess, lambda x: x / 255.):
        a_train = base.predict(pre(x_train.astype('float32')), verbose=0)
        a_test = base.predict(pre(x_test.astype('float32')), verbose=0)
        scores.append(head_score(a_train, a_test))
    own, plain = scores
    print(f'{name:<16} {base.count_params():>12,} {own:>10.4f} {plain:>10.4f}')
