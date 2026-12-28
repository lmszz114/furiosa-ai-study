import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

x, y = load_diabetes(return_X_y=True)
x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.8, random_state=1)

LR = 0.1
p_train = np.full(len(y_train), y_train.mean())      # 첫 예측은 평균이다
p_test = np.full(len(y_test), y_train.mean())
for step in range(1, 101):
    residual = y_train - p_train                      # 아직 맞히지 못한 만큼
    tree = DecisionTreeRegressor(max_depth=2, random_state=1).fit(x_train, residual)
    p_train += LR * tree.predict(x_train)             # 조금씩 고친다
    p_test += LR * tree.predict(x_test)
    if step in (1, 10, 30, 100):
        print(f'{step:>3}그루 / 훈련 R2 {r2_score(y_train, p_train):.4f}'
              f' / 평가 R2 {r2_score(y_test, p_test):.4f}')

model = GradientBoostingRegressor(n_estimators=100, learning_rate=LR, max_depth=2,
                                  random_state=1).fit(x_train, y_train)
print('사이킷런 / 평가 R2', round(model.score(x_test, y_test), 4))
