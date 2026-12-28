from math import comb

def majority(n, p):
    """맞힐 확률이 p인 모델 n개가 다수결을 할 때 맞힐 확률"""
    return sum(comb(n, k) * p ** k * (1 - p) ** (n - k)
               for k in range(n // 2 + 1, n + 1))

for p in (0.7, 0.5, 0.4):
    print(f'한 개의 정확도 {p} :', [round(majority(n, p), 3) for n in (1, 5, 25, 101)])
