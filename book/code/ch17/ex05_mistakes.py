import warnings
import torch
import torch.nn as nn

warnings.filterwarnings('ignore')
x = torch.arange(1., 6.).unsqueeze(1)              # (5, 1)
y = 2 * x                                          # 정답은 2배

def train(y, zero_grad=True):
    torch.manual_seed(1)
    model = nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.03)
    for _ in range(500):
        if zero_grad:
            optimizer.zero_grad()
        loss = nn.MSELoss()(model(x), y)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        return loss.item(), model(torch.tensor([[6.]])).item()

print('바르게            : loss %.4f / 6의 예측 %.4f' % train(y))
print('zero_grad 빠뜨림  : loss %.4f / 6의 예측 %.4f' % train(y, zero_grad=False))
print('y를 (5,)로 넣음   : loss %.4f / 6의 예측 %.4f' % train(y.squeeze()))
