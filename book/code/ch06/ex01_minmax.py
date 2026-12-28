import numpy as np
from sklearn.preprocessing import MinMaxScaler

x_train = np.array([[10, 1000], [20, 3000], [30, 5000]])
x_test = np.array([[15, 6000]])

# 공식대로 직접 계산
low, high = x_train.min(axis=0), x_train.max(axis=0)
print('최솟값 :', low, '최댓값 :', high)
print((x_train - low) / (high - low))

# 사이킷런으로 검산
scaler = MinMaxScaler()
scaler.fit(x_train)                 # 최솟값과 최댓값을 기억한다
print(scaler.transform(x_train))    # 기억한 값으로 바꾼다
print(scaler.transform(x_test))     # 평가 데이터도 같은 값으로 바꾼다
