import sys
import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import BatchNormalization
from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam

LR = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-5
tf.keras.utils.set_random_seed(1)

f = np.load('./save/flowers_96.npz')
x_train, y_train, x_test, y_test = [
    f[k] for k in ('x_train', 'y_train', 'x_test', 'y_test')
]
order = np.random.default_rng(1).permutation(len(x_train))
x_train, y_train = x_train[order], y_train[order]

model = load_model('./save/flowers_mobilenet.keras')   # 분류기 훈련을 마친 모델
print('미세 조정 전 :', round(model.evaluate(x_test, y_test, verbose=0)[1], 4))

base = [m for m in model.layers if 'mobilenet' in m.name][0]
base.trainable = True
for layer in base.layers[:100]:                # 앞쪽 100개 층은 그대로 둔다
    layer.trainable = False
for layer in base.layers:                      # 배치 정규화는 모두 동결한다
    if isinstance(layer, BatchNormalization):
        layer.trainable = False
print('훈련 대상 가중치 묶음 :', len(model.trainable_weights), '/', len(model.weights))

model.compile(loss='sparse_categorical_crossentropy', optimizer=Adam(LR),
              metrics=['accuracy'])            # 동결을 바꿨으면 다시 compile한다
es = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
hist = model.fit(x_train, y_train, epochs=10, batch_size=32, verbose=0,
                 validation_split=0.2, callbacks=[es]).history
print('학습률', LR, '/ 검증 loss :', [round(v, 3) for v in hist['val_loss']])
print('미세 조정 후 :', round(model.evaluate(x_test, y_test, verbose=0)[1], 4))
