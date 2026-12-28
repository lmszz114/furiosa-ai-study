import datetime
import glob
import os
import tensorflow as tf
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam

tf.keras.utils.set_random_seed(1)

#1. 데이터
x, y = load_diabetes(return_X_y=True)
x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.75, random_state=300,
)

#2. 모델 구성
model = Sequential()
model.add(Dense(128, activation='relu', input_dim=10))
model.add(Dropout(0.3))
model.add(Dense(128, activation='relu'))
model.add(Dropout(0.3))
model.add(Dense(1))

#3. 컴파일, 훈련
model.compile(loss='mse', optimizer=Adam(learning_rate=0.005))
now = datetime.datetime.now().strftime('%m%d_%H%M')
folder = f'./save/diabetes_{now}/'
os.makedirs(folder, exist_ok=True)

es = EarlyStopping(monitor='val_loss', mode='min', patience=20,
                   restore_best_weights=True)
mcp = ModelCheckpoint(
    filepath=folder + '{epoch:04d}-{val_loss:.0f}.keras',
    monitor='val_loss', mode='min',
    save_best_only=True,              # 기록을 깰 때만 저장한다
)
model.fit(x_train, y_train, epochs=100, batch_size=16, verbose=0,
          validation_split=0.2, callbacks=[es, mcp])

#4. 평가
files = sorted(glob.glob(folder + '*.keras'))
print('저장된 파일 수 :', len(files))
print('마지막 파일    :', os.path.basename(files[-1]))

best = load_model(files[-1])          # 훈련 없이 불러와서 바로 채점
print('메모리의 모델  :', round(model.evaluate(x_test, y_test, verbose=0), 2))
print('불러온 모델    :', round(best.evaluate(x_test, y_test, verbose=0), 2))
