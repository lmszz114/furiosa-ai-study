import os
import joblib
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

x, y = load_diabetes(return_X_y=True)
x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.8, random_state=1)
os.makedirs('./save', exist_ok=True)

#1. 스케일러와 모델을 함께 저장한다
svr = make_pipeline(StandardScaler(), SVR(C=30)).fit(x_train, y_train)
joblib.dump(svr, './save/svr.joblib')

#2. XGBoost는 전용 저장 기능을 쓴다
xgb = XGBRegressor(n_estimators=100, max_depth=2, learning_rate=0.1)
xgb.fit(x_train, y_train)
xgb.save_model('./save/xgb.json')

print('svr :', round(svr.score(x_test, y_test), 4))
print('xgb :', round(xgb.score(x_test, y_test), 4))
