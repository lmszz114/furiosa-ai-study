import numpy as np
import pandas as pd

df = pd.DataFrame({
    'x1': [1, 2, 3, 4, 5],                 # y와 함께 커진다
    'x2': [5, 4, 3, 2, 1],                 # y와 반대로 움직인다
    'x3': [-1000, 50, 7, 100, -1100],      # 규칙이 없다
    'x4': [4, 1, 0, 1, 4],                 # (x1 - 3)의 제곱
    'y': [2, 3, 4, 5, 6],
})
print(df.corr().round(3)['y'].to_string())
