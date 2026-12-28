import time
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor, early_stopping
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

#1. 데이터: 훈련 / 검증 / 평가로 나눈다
df = pd.read_csv('./data/bike/train.csv')
date = pd.to_datetime(df['datetime'])
df['hour'], df['weekday'] = date.dt.hour, date.dt.day_of_week
df['month'], df['year'] = date.dt.month, date.dt.year
x = df.drop(columns=['datetime', 'casual', 'registered', 'count'])
y = df['count']
x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.75, random_state=1)
x_tr, x_val, y_tr, y_val = train_test_split(
    x_train, y_train, train_size=0.8, random_state=1)

#2. 모델: 2000그루까지 허락하고 50그루 동안 나아지지 않으면 멈춘다
common = {'n_estimators': 2000, 'learning_rate': 0.05, 'random_state': 1}
xgb = XGBRegressor(**common, max_depth=6, early_stopping_rounds=50)
lgb = LGBMRegressor(**common, verbose=-1)
cat = CatBoostRegressor(**common, verbose=0, early_stopping_rounds=50,
                        allow_writing_files=False)

#3. 훈련, 평가
for model, options in [
    (xgb, {'verbose': False}),
    (lgb, {'callbacks': [early_stopping(50, verbose=False)]}),
    (cat, {}),
]:
    start = time.time()
    model.fit(x_tr, y_tr, eval_set=[(x_val, y_val)], **options)
    spent = time.time() - start
    best = model.best_iteration if model is xgb else model.best_iteration_
    print(f'{type(model).__name__:<18} 가장 좋은 지점 {best:>5} / 평가 R2 '
          f'{model.score(x_test, y_test):.4f} / {spent:.1f}초')
