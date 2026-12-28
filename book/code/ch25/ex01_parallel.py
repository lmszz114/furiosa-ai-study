import time
import numpy as np

rng = np.random.default_rng(0)
w = rng.normal(size=(1000, 1000)).astype('float32')  # 가중치 백만 개
x = rng.normal(size=1000).astype('float32')

#1. 한 번에 하나씩 곱하고 더한다
start = time.perf_counter()
one = [sum(float(a) * float(b) for a, b in zip(row, x)) for row in w]
loop = time.perf_counter() - start

#2. 여러 개를 한꺼번에 곱하고 더한다
repeat = 100
start = time.perf_counter()
for _ in range(repeat):
    many = w @ x
vector = (time.perf_counter() - start) / repeat

print('결과가 같은가 :', np.allclose(one, many, atol=1e-3))
print(f'하나씩     : {loop * 1000:8.2f} 밀리초')
print(f'한꺼번에   : {vector * 1000:8.2f} 밀리초')
print(f'차이       : {loop / vector:8.0f}배')
