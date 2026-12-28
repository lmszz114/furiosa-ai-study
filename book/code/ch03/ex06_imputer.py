import numpy as np
from sklearn.experimental import enable_iterative_imputer   # 아래 줄보다 먼저 와야 한다
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer

# 두 번째 열은 첫 번째 열의 두 배다
data = np.array([[1, 2], [2, 4], [3, 6], [6, np.nan], [7, 14], [10, 20]])

for imputer in [
    SimpleImputer(strategy='mean'),
    KNNImputer(n_neighbors=2),
    IterativeImputer(random_state=1),
]:
    filled = imputer.fit_transform(data)
    print(type(imputer).__name__, ':', round(filled[3, 1], 2))
