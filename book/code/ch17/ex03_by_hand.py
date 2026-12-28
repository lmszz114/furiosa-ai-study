import torch

LR = 0.1
x1, x2, y = 1.0, 2.0, 1.0

#1. 손으로 계산하기
w1, w2 = 0.1, 0.1
y_hat = x1 * w1 + x2 * w2
g1 = 2 * (y - y_hat) * (-x1)
g2 = 2 * (y - y_hat) * (-x2)
print(f'예측 {y_hat:.2f} / loss {(y - y_hat) ** 2:.2f} / 기울기 {g1:.2f} {g2:.2f}')
w1, w2 = w1 - LR * g1, w2 - LR * g2
print(f'손   : w1 {w1:.2f} w2 {w2:.2f} / 새 예측 {x1 * w1 + x2 * w2:.2f}')

#2. PyTorch에 맡기기
x = torch.tensor([x1, x2])
w = torch.tensor([0.1, 0.1], requires_grad=True)
optimizer = torch.optim.SGD([w], lr=LR)
loss = (y - (x * w).sum()) ** 2
loss.backward()
print('자동 미분 기울기 :', w.grad)
optimizer.step()
print('자동 : w', w.detach())
