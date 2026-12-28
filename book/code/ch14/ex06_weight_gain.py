import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

x, y = load_diabetes(return_X_y=True, as_frame=True)
x['noise'] = np.random.default_rng(1).normal(size=len(x))     # 아무 뜻 없는 난수 열
x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.8, random_state=1)

model = XGBRegressor(n_estimators=100, max_depth=3, learning_rate=0.1)
model.fit(x_train, y_train)
print('R2 :', round(model.score(x_test, y_test), 4))

booster = model.get_booster()
table = pd.DataFrame({
    '기본값': pd.Series(model.feature_importances_, index=x.columns),
    'gain': pd.Series(booster.get_score(importance_type='gain')),
    'weight': pd.Series(booster.get_score(importance_type='weight')),
})
table['gain'] /= table['gain'].sum()                          # 합이 1이 되게 맞춘다
result = permutation_importance(model, x_test, y_test, n_repeats=30, random_state=1)
table['permutation'] = result.importances_mean
print(table.round(3).sort_values('gain', ascending=False))
