import joblib
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

x, y = load_diabetes(return_X_y=True)
_, x_test, _, y_test = train_test_split(x, y, train_size=0.8, random_state=1)

svr = joblib.load('./save/svr.joblib')          # 스케일러까지 되살아난다
xgb = XGBRegressor()                            # 빈 모델을 만들고
xgb.load_model('./save/xgb.json')               # 내용을 채운다

print('svr :', round(svr.score(x_test, y_test), 4))
print('xgb :', round(xgb.score(x_test, y_test), 4))
