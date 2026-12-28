import numpy as np

# 정답이 동전 던지기라 어떤 모델도 0.5를 넘을 수 없는 문제
rng = np.random.default_rng(1)
y_test = rng.integers(0, 2, 100)            # 점수를 보며 모델을 고를 때 쓴 평가 데이터
y_new = rng.integers(0, 2, 10000)           # 나중에 만날 진짜 데이터

for trials in (1, 10, 100, 1000):
    best, real = [], []
    for _ in range(200):                    # 같은 실험을 200번 되풀이해 평균을 낸다
        guess = rng.integers(0, 2, (trials, 100))          # 찍는 모델 여러 개
        best.append((guess == y_test).mean(axis=1).max())
        real.append((rng.integers(0, 2, 10000) == y_new).mean())
    print(f'{trials:>5}개 중 최고점 : {np.mean(best):.3f}',
          f'/ 새 데이터 : {np.mean(real):.3f}')
