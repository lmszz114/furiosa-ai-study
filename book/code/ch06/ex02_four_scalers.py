import numpy as np
from sklearn.preprocessing import (
    MaxAbsScaler, MinMaxScaler, RobustScaler, StandardScaler,
)

x = np.array([1, 2, 3, 4, 100]).reshape(-1, 1)    # 100은 이상치

for scaler in [MinMaxScaler(), StandardScaler(), MaxAbsScaler(), RobustScaler()]:
    result = scaler.fit_transform(x).reshape(-1)
    print(f'{type(scaler).__name__:15s}', result.round(2))
