import os
import sys
import time
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import image_dataset_from_directory

SIZE = int(sys.argv[1]) if len(sys.argv) > 1 else 64      # 사진 한 변의 크기
FILE = f'./save/flowers_{SIZE}.npz'

start = time.time()
data = image_dataset_from_directory(
    './data/flowers/', image_size=(SIZE, SIZE), batch_size=None,
    shuffle=False,
)
x, y = [], []
for image, label in data:
    x.append(image.numpy().astype('uint8'))    # 0~255 정수로 저장해 용량을 줄인다
    y.append(int(label))
x, y = np.array(x), np.array(y)
print('사진 읽기 :', round(time.time() - start, 1), '초')

x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.8, random_state=1, stratify=y,
)
os.makedirs('./save', exist_ok=True)
np.savez(FILE, x_train=x_train, x_test=x_test, y_train=y_train, y_test=y_test)

start = time.time()
f = np.load(FILE)
x_train, y_train = f['x_train'], f['y_train']
print('파일 읽기 :', round(time.time() - start, 2), '초')
print(x_train.shape, f['x_test'].shape, x_train.dtype)
print('종류별 장수 :', np.unique(y_train, return_counts=True)[1])
print('파일 크기 :', os.path.getsize(FILE) // 1024 ** 2, 'MB')
