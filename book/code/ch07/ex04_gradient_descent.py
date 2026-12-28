f = lambda x: x ** 2 - 4 * x + 6        # 손실 함수
gradient = lambda x: 2 * x - 4          # 손실 함수를 미분한 것

x = -10.0
learning_rate = 0.1

print(' 0회', x, f(x))
for i in range(1, 51):
    x = x - learning_rate * gradient(x)
    if i in (1, 2, 3, 10, 30, 50):
        print(f'{i:2d}회', round(x, 4), round(f(x), 4))
