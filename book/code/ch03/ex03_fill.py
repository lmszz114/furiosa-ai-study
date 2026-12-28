import numpy as np
import pandas as pd

df = pd.DataFrame({
    'x1': [2, np.nan, 6, 8, 10],
    'x2': [2, 4, np.nan, 8, np.nan],
    'x3': [np.nan, 4, np.nan, 8, 90],
})
print(df)

print('행 삭제:', df.dropna().shape)
print('열 삭제:', df.dropna(axis=1).shape)

print(pd.DataFrame({
    '원본': df['x3'],
    '0': df['x3'].fillna(0),
    '평균': df['x3'].fillna(df['x3'].mean()),
    '중위값': df['x3'].fillna(df['x3'].median()),
    'ffill': df['x3'].ffill(),
    'bfill': df['x3'].bfill(),
}))
