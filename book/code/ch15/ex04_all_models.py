import time
import warnings
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import (
    StratifiedKFold, cross_val_score, train_test_split,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils import all_estimators

warnings.filterwarnings('ignore')

x, y = load_digits(return_X_y=True)
x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.8, random_state=1, stratify=y)
kfold = StratifiedKFold(n_splits=3, shuffle=True, random_state=1)

models = all_estimators(type_filter='classifier')
result, failed = [], []
for name, Model in models:
    start = time.time()
    try:
        model = make_pipeline(StandardScaler(), Model())
        scores = cross_val_score(model, x_train, y_train, cv=kfold,
                                 error_score='raise')
        result.append((np.mean(scores), name, time.time() - start))
    except Exception:                        # 추가 설정이 필요한 모델은 건너뛴다
        failed.append(name)

print('모델', len(models), '개 / 성공', len(result), '개 / 건너뜀', len(failed), '개')
for score, name, spent in sorted(result, reverse=True)[:8]:
    print(f'{name:<32} {score:.4f} {spent:6.1f}초')
