import torch
import torch.nn as nn
import torch.optim as optim

torch.manual_seed(1)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

#1. 데이터
x = torch.tensor([[1.], [2.], [3.]]).to(DEVICE)
y = torch.tensor([[1.], [2.], [3.]]).to(DEVICE)

#2. 모델 구성
model = nn.Linear(1, 1).to(DEVICE)                 # Dense(1)과 같다

#3. 컴파일, 훈련
criterion = nn.MSELoss()                           # loss='mse'
optimizer = optim.SGD(model.parameters(), lr=0.1)  # optimizer='sgd'

for epoch in range(1, 201):
    optimizer.zero_grad()                          # 1) 지난 기울기를 지운다
    y_predict = model(x)                           # 2) 예측한다
    loss = criterion(y_predict, y)                 # 3) loss를 구한다
    loss.backward()                                # 4) 기울기를 구한다
    optimizer.step()                               # 5) 가중치를 고친다
    if epoch in (1, 10, 50, 200):
        print(f'epoch {epoch:>3} / loss {loss.item():.6f}')

#4. 평가, 예측
model.eval()
with torch.no_grad():
    result = model(torch.tensor([[4.]]).to(DEVICE))
print('4의 예측 :', round(result.item(), 4))
print('w :', round(model.weight.item(), 4), '/ b :', round(model.bias.item(), 4))
