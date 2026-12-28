import sys
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import img_to_array, load_img

names = ['daisy', 'dandelion', 'roses', 'sunflowers', 'tulips']
file = './data/flowers/sunflowers/1297092593_e573c0a3d6.jpg'      # 판별할 사진
if len(sys.argv) > 1:
    file = sys.argv[1]

img = load_img(file, target_size=(64, 64), interpolation='bilinear')
x = img_to_array(img)
print('한 장 :', x.shape)
x = np.expand_dims(x, axis=0)                  # 맨 앞에 장수 1을 붙인다
print('모델에 넣을 모양 :', x.shape)

model = load_model('./save/flowers.keras')
p = model.predict(x, verbose=0)[0]
for i in np.argsort(p)[::-1]:                  # 확률이 높은 순서대로
    print(f'{names[i]:<11} {p[i]:.3f}')
