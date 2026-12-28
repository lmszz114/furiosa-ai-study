import numpy as np
from ml_dtypes import bfloat16, float8_e4m3fn, finfo

values = np.array([0.1, 3.14159, 100.7], dtype='float32')
print(f'{"형식":8}{"바이트":>4}  {"0.1":>10}{"3.14159":>10}{"100.7":>9}{"최댓값":>12}')
for name, kind in [('FP32', np.float32), ('BF16', bfloat16), ('FP16', np.float16),
                   ('FP8', float8_e4m3fn)]:
    a, b, c = values.astype(kind).astype('float32')
    print(f'{name:10}{np.dtype(kind).itemsize:>4}  {a:>10.6f}{b:>10.5f}{c:>9.3f}'
          f'{float(finfo(kind).max):>14.3g}')

#1. FP8이 1과 2 사이에서 나타낼 수 있는 값
every = np.arange(256, dtype='uint8').view(float8_e4m3fn).astype('float32')
print('1과 2 사이 :', sorted(every[(every >= 1) & (every <= 2)].tolist()))
