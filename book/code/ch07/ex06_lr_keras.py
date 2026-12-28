import numpy as np
import tensorflow as tf
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.callbacks import ReduceLROnPlateau
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.optimizers import Adam

#1. 데이터
x, y = load_diabetes(return_X_y=True)
x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.75, random_state=300,
)
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)

def train(lr, callbacks=None):
    tf.keras.utils.set_random_seed(1)
    model = Sequential([
        Input(shape=(10,)),
        Dense(32, activation='relu'),
        Dense(32, activation='relu'),
        Dense(1),
    ])
    model.compile(loss='mse', optimizer=Adam(learning_rate=lr))
    hist = model.fit(x_train, y_train, epochs=50, batch_size=32, verbose=0,
                     validation_split=0.2, callbacks=callbacks)
    return hist.history

for lr in [0.00001, 0.0001, 0.001, 0.01, 0.1, 1.0]:
    h = train(lr)
    print(f"lr={lr:<7} 최소 val_loss {min(h['val_loss']):8.0f} "
          f"({np.argmin(h['val_loss']) + 1}번째) / 마지막 {h['val_loss'][-1]:8.0f}")

rlr = ReduceLROnPlateau(monitor='val_loss', mode='min', patience=5, factor=0.5)
h = train(0.01, [rlr])
rates = {round(float(v), 6) for v in h['learning_rate']}
print('학습률 변화 :', sorted(rates, reverse=True))
print('마지막 val_loss :', round(h['val_loss'][-1]))
