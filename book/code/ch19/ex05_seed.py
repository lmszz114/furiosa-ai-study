import random
import numpy as np
import torch
import torch.nn as nn

def set_seed(seed):
    random.seed(seed)                              # 파이썬
    np.random.seed(seed)                           # 넘파이
    torch.manual_seed(seed)                        # PyTorch(CPU와 GPU)

print('고정하지 않음 :', [round(nn.Linear(1, 1).weight.item(), 4) for _ in range(3)])

result = []
for _ in range(3):
    set_seed(1)
    result.append(round(nn.Linear(1, 1).weight.item(), 4))
print('매번 고정     :', result)
