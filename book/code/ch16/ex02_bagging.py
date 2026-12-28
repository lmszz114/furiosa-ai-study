import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.ensemble import BaggingRegressor, RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_score
from sklearn.tree import DecisionTreeRegressor

#1. 복원추출하면 원래 데이터의 몇 %가 뽑힐까
rng = np.random.default_rng(1)
pick = rng.integers(0, 10000, 10000)
print('한 번이라도 뽑힌 비율 :', len(np.unique(pick)) / 10000)

#2. 트리 한 그루와 여러 그루
x, y = load_diabetes(return_X_y=True)
kfold = KFold(n_splits=5, shuffle=True, random_state=1)
tree = DecisionTreeRegressor(random_state=1)
for name, model in [
    ('트리 1그루', tree),
    ('배깅 10그루', BaggingRegressor(tree, n_estimators=10, random_state=1)),
    ('배깅 100그루', BaggingRegressor(tree, n_estimators=100, random_state=1)),
    ('랜덤 포레스트 100그루', RandomForestRegressor(max_features=0.3, random_state=1)),
]:
    scores = cross_val_score(model, x, y, cv=kfold)
    print(name, '/ R2 :', round(np.mean(scores), 4))
