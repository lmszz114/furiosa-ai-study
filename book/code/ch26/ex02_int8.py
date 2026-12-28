import numpy as np

def quantize(w, bits):
    limit = 2 ** (bits - 1) - 1                    # 8비트면 127, 4비트면 7
    scale = np.abs(w).max() / limit                # 정수 한 칸의 크기
    q = np.round(w / scale).clip(-limit, limit).astype('int8')
    return q, scale

w = np.array([0.42, -1.27, 0.03, 0.88, -0.51], dtype='float32')
for bits in [8, 4]:
    q, scale = quantize(w, bits)
    print(f'{bits}비트  한 칸 {scale:.4f}  정수 {q}')
    print('       되돌린 값', (q * scale).round(3))

#1. 튀는 값 하나가 섞이면
rng = np.random.default_rng(0)
w = rng.normal(0, 0.1, 4096).astype('float32')
w[7] = 3.0

def error(w, bits, size):                          # size개씩 묶어 배율을 따로 둔다
    back = []
    for part in w.reshape(-1, size):
        q, scale = quantize(part, bits)
        back.append(q * scale)
    return np.abs(np.concatenate(back) - w).mean()

print()
for size in [4096, 256, 32]:
    print(f'배율 하나에 {size:>4}개 : 평균 오차 8비트 {error(w, 8, size):.4f}'
          f'  4비트 {error(w, 4, size):.4f}')
