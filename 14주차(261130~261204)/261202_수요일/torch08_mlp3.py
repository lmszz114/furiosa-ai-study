import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

#1. 데이터
x = np.array(range(10))
y = np.array([[1,2,3,4,5,6,7,8,9,10],
             [10,9,8,7,6,5,4,3,2,1],
             [9,8,7,6,5,4,3,2,1,0]]).transpose()
print(x.shape, y.shape) # (10,) (10,3)

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')

x = torch.FloatTensor(x).unsqueeze(1).to(DEVICE)   # (10,) -> (10, 1) : 행=샘플, 열=특성 1개
print(x)
print(x.shape)  # torch.Size([10, 1])
print(x.size()) # torch.Size([10, 1])

y = torch.FloatTensor(y).to(DEVICE)     # 이미 (10, 3) 이므로 unsqueeze 불필요
print(y.size()) # torch.Size([10, 3])

###################### Standard Scaling ######################
x_mean = torch.mean(x, dim=0)   # 컬럼(특성)별 평균
x_std = torch.std(x, dim=0)     # 컬럼(특성)별 표준편차
x = (x - x_mean) / x_std
##############################################################


#2. 모델 구성
model = nn.Sequential(
    nn.Linear(1, 5),
    nn.Linear(5, 4),
    nn.Linear(4, 3),
    nn.Linear(3, 2),
    nn.Linear(2, 3),
).to(DEVICE)



#3. 컴파일, 훈련
# model.compile(loss='mse', optimizer='adam')
criterion = nn.MSELoss()
# optimizer = optim.Adam(model.parameters(), lr=0.01)
optimizer = optim.SGD(model.parameters(), lr=0.01)

def train(model, criterion, optimizer, x, y):
    model.train()
    
    optimizer.zero_grad()

    hypothesis = model(x)

    loss = criterion(hypothesis, y) # loss=mse() 시그마(y-hypothesis)^2 / n

    loss.backward() # 기울기(gradient)값까지만 계산.

    optimizer.step() # 가중치 갱신이 들어감

    return loss.item()

epochs = 100
for epochs in range(1, epochs+1):
    loss = train(model, criterion, optimizer, x, y)
    print("epoch: {}, loss: {}".format(epochs, loss))

#4. 평가, 예측
# loss = model.evaluate(x, y)
def evaluate(model, criterion, x, y):
    model.eval()    # 평가 모드

    with torch.no_grad():
        y_predict = model(x)
        loss2 = criterion(y, y_predict)

    return loss2.item()

last_loss = evaluate(model, criterion, x, y)
print("최종 loss : ", last_loss)

# [[10]] <-- 예측 해보기 (정답 근처: [11, 0, -1])

x_pred = (torch.Tensor([[10]]).to(DEVICE) - x_mean) / x_std
with torch.no_grad():
    result = model(x_pred)
print("[10]의 예측값 : ", result)
print("[10]의 예측값 : ", result.squeeze().tolist())   # 출력이 3개라 .item() 대신 .tolist()