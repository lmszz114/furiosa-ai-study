from sklearn.datasets import load_iris
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

x, y = load_iris(return_X_y=True)
names = ['꽃받침 길이', '꽃받침 너비', '꽃잎 길이', '꽃잎 너비']
x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.8, random_state=1, stratify=y)

for Model in (DecisionTreeClassifier, RandomForestClassifier,
              GradientBoostingClassifier, XGBClassifier):
    model = Model(random_state=1).fit(x_train, y_train)
    print(Model.__name__, '/ accuracy', round(model.score(x_test, y_test), 4))
    for name, value in zip(names, model.feature_importances_):
        print(f'   {name} {value:.3f}', end='')
    print()
