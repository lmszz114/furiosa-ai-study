import numpy as np
from sklearn.model_selection import train_test_split

x = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
y = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])

x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    train_size=0.7,
    random_state=1004,
)

print('x_train :', x_train)
print('x_test  :', x_test)
print('y_train :', y_train)
print('y_test  :', y_test)
