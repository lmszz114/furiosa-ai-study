import time
import numpy as np

rng = np.random.default_rng(0)
dim, steps = 256, 400
Wq, Wk, Wv = (rng.normal(0, dim ** -0.5, (dim, dim)) for _ in range(3))
start = rng.normal(size=dim)

def attend(q, K, V):                     # 지난 토큰을 얼마나 참고할지 정해 섞는다
    score = K @ q / np.sqrt(dim)
    weight = np.exp(score - score.max())
    return weight / weight.sum() @ V

def generate(cache):
    xs, Ks, Vs, made = [start], [], [], 0
    for _ in range(steps):
        if cache:                                  # 새 토큰의 K와 V만 만든다
            Ks.append(xs[-1] @ Wk)
            Vs.append(xs[-1] @ Wv)
            made += 1
        else:                                      # 처음부터 모두 다시 만든다
            Ks = [x @ Wk for x in xs]
            Vs = [x @ Wv for x in xs]
            made += len(xs)
        out = attend(xs[-1] @ Wq, np.array(Ks), np.array(Vs))
        xs.append(out / np.linalg.norm(out) * np.sqrt(dim))
    return np.array(xs), made

for cache in [False, True]:
    begin = time.perf_counter()
    result, made = generate(cache)
    print(f'캐시 {str(cache):5} : K와 V를 만든 횟수 {made:>6}'
          f'  {time.perf_counter() - begin:.2f}초')
    if not cache:
        answer = result
print('결과가 같은가 :', np.allclose(answer, result))
