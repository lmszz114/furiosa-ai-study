import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

df = pd.read_csv('./data/jena/jena_climate_2009_2016.csv', index_col=0)
print(df.shape)
t = df['T (degC)'].to_numpy()
others = df.drop(columns='T (degC)').to_numpy()       # 같은 시각의 다른 측정값
cut = -144                                            # 마지막 하루로 채점한다

model = LinearRegression().fit(others[:cut], t[:cut])
print('10분 전 온도를 그대로 답하기 R2        :',
      round(r2_score(t[cut:], t[cut - 1:-1]), 5))
print('같은 시각의 다른 값으로 온도 맞히기 R2 :',
      round(r2_score(t[cut:], model.predict(others[cut:])), 5))
