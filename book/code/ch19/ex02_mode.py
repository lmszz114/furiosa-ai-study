import torch
import torch.nn as nn

torch.manual_seed(1)
dropout = nn.Dropout(0.5)
x = torch.ones(1, 6, requires_grad=True)

dropout.train()
print('train()           :', dropout(x).detach())

with torch.no_grad():                    # 기록만 끈다. Dropout은 그대로 켜져 있다
    print('train() + no_grad :', dropout(x))

dropout.eval()
output = dropout(x)
print('eval()            :', output.detach(), '/ 기울기 기록 :', output.requires_grad)
