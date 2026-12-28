import sys
import time
from sklearn.datasets import load_digits
from sklearn.experimental import enable_halving_search_cv  # 아래 줄보다 먼저 와야 한다
from sklearn.model_selection import (
    GridSearchCV, HalvingGridSearchCV, RandomizedSearchCV,
    StratifiedKFold, train_test_split,
)
from xgboost import XGBClassifier

KIND = sys.argv[1] if len(sys.argv) > 1 else 'grid'           # grid, random, halving

#1. 데이터
x, y = load_digits(return_X_y=True)
x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.8, random_state=1, stratify=y)
kfold = StratifiedKFold(n_splits=3, shuffle=True, random_state=1)

#2. 모델과 후보: 3 x 3 x 3 x 2 = 54가지
params = {
    'learning_rate': [0.3, 0.1, 0.03],
    'max_depth': [2, 4, 6],
    'subsample': [0.6, 0.8, 1.0],
    'colsample_bytree': [0.5, 1.0],
}
base = XGBClassifier(n_estimators=100, n_jobs=1, random_state=1)
if KIND == 'grid':
    model = GridSearchCV(base, params, cv=kfold, n_jobs=2)
elif KIND == 'random':
    model = RandomizedSearchCV(base, params, n_iter=10, cv=kfold,
                               n_jobs=2, random_state=1)
else:
    model = HalvingGridSearchCV(base, params, factor=3, min_resources=150, cv=kfold,
                                n_jobs=2, random_state=1)

#3. 훈련
start = time.time()
model.fit(x_train, y_train)
spent = time.time() - start
if KIND != 'halving':
    count = len(model.cv_results_['params'])
    print(KIND, '/ 시험한 조합 :', count, f'/ {spent:.1f}초')
else:
    print(KIND, f'/ {spent:.1f}초')
    print('라운드별 후보 수 :', model.n_candidates_,
          '/ 데이터 수 :', model.n_resources_)

#4. 평가
print('가장 좋은 조합 :')
print('  ', ', '.join(f'{k}={v}' for k, v in sorted(model.best_params_.items())))
print('교차검증 점수 :', round(model.best_score_, 4),
      '/ 평가 데이터 :', round(model.score(x_test, y_test), 4))
