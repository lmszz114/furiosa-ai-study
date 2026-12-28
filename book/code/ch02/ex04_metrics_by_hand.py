import numpy as np
from sklearn.metrics import mean_squared_error, r2_score

y_true = np.array([10, 20, 30, 40])
y_pred = np.array([12, 18, 33, 39])

# 공식대로 직접 계산
error = y_true - y_pred
mse = np.mean(error ** 2)
rmse = np.sqrt(mse)
baseline = np.mean((y_true - y_true.mean()) ** 2)
r2 = 1 - mse / baseline

print('오차     :', error)
print('MSE      :', mse)
print('RMSE     :', round(rmse, 4))
print('기준 MSE :', baseline)
print('R2       :', r2)

# 사이킷런 함수로 검산
print('sklearn  :', mean_squared_error(y_true, y_pred), r2_score(y_true, y_pred))
