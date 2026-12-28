import torch
import torch.nn as nn

target = torch.tensor([0.])                        # 정답은 0
for value in (2., 20., 200.):                      # 점점 더 크게 틀린 출력
    a = torch.tensor([value], requires_grad=True)
    nn.BCELoss()(torch.sigmoid(a), target).backward()
    b = torch.tensor([value], requires_grad=True)
    nn.BCEWithLogitsLoss()(b, target).backward()
    print(f'출력 {value:>5} / Sigmoid + BCELoss 기울기 {a.grad.item():.4f}'
          f' / BCEWithLogitsLoss 기울기 {b.grad.item():.4f}')
