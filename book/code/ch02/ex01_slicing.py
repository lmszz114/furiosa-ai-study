import numpy as np

x = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
y = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])

x_train, x_test = x[:7], x[7:]
y_train, y_test = y[:7], y[7:]

print('x_train :', x_train)
print('x_test  :', x_test)
