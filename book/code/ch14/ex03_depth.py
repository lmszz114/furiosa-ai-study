from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

x, y = load_diabetes(return_X_y=True)
x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.8, random_state=1)

print('깊이  잎 개수  훈련 R2   평가 R2')
for depth in (1, 2, 3, 5, 8, None):
    model = DecisionTreeRegressor(max_depth=depth, random_state=1)
    model.fit(x_train, y_train)
    r2_train, r2_test = model.score(x_train, y_train), model.score(x_test, y_test)
    leaves = model.get_n_leaves()
    print(f'{str(depth):<5} {leaves:>6} {r2_train:>9.4f} {r2_test:>9.4f}')
