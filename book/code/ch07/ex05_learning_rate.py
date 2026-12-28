f = lambda x: x ** 2 - 4 * x + 6
gradient = lambda x: 2 * x - 4

for lr in [0.001, 0.1, 0.9, 1.0, 1.1]:
    x = -10.0
    for _ in range(50):
        x = x - lr * gradient(x)
    print(f'lr={lr:<6} 50회 뒤 x = {x:.3f}, loss = {f(x):.3f}')
