import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from tensorflow.keras.utils import to_categorical

y = np.array([0, 1, 2, 1])

print(to_categorical(y))                                  # 방법 1. 케라스
print(pd.get_dummies(y, dtype=int).values)                # 방법 2. pandas
ohe = OneHotEncoder(sparse_output=False)
print(ohe.fit_transform(y.reshape(-1, 1)))                # 방법 3. 사이킷런

z = np.array([1, 2, 3])                                   # 1부터 시작하는 라벨
print('to_categorical :', to_categorical(z).shape)
print('get_dummies    :', pd.get_dummies(z).shape)
