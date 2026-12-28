import numpy as np
import torch

a = torch.tensor([1., 2., 3.])
b = torch.tensor([4., 5., 6.])
print('더하기 :', a + b)
print('모양   :', a.shape, '/ 자료형 :', a.dtype, '/ 장치 :', a.device)

# 정수만 넣으면 정수 텐서가 된다
print('정수   :', torch.tensor([1, 2, 3]).dtype)

# 넘파이 배열은 float64라서 float32로 바꿔 준다
array = np.array([1.5, 2.5, 3.5])
print('넘파이 :', torch.tensor(array).dtype)
print('변환   :', torch.tensor(array, dtype=torch.float32).dtype)

# (3,)을 (3, 1)로: 모델은 (샘플 수, 열 수) 모양을 받는다
c = a.unsqueeze(1)
print('unsqueeze :', c.shape, '/ squeeze :', c.squeeze().shape)

# 값을 파이썬 숫자나 넘파이 배열로 꺼내기
print('item :', a.sum().item(), '/ numpy :', a.numpy())
