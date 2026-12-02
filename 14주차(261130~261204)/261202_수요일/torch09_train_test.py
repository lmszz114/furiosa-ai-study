import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

#1. 데이터
x = np.array([1,2,3,4,5,6,7,8,9,10])
y = np.array([1,2,3,4,5,6,7,8,9,10])

#아래는 직접 나누는 방법
x_train = np.array([1,2,3,4,5,6,7])
y_train = np.array([1,2,3,4,5,6,7])
x_test = np.array([8,9,10]) 
y_test = np.array([8,9,10])


USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')

x_train = torch.FloatTensor(x_train).unsqueeze(1).to(DEVICE)  # (7,) -> (7, 1) : 행=샘플, 열=특성 1개
y_train = torch.FloatTensor(y_train).unsqueeze(1).to(DEVICE)  # (7, 1)
x_test = torch.FloatTensor(x_test).unsqueeze(1).to(DEVICE)    # (3,) -> (3, 1)
y_test = torch.FloatTensor(y_test).unsqueeze(1).to(DEVICE)    # (3, 1)
print(x_train.shape, y_train.shape)  # torch.Size([7, 1]) torch.Size([7, 1])
print(x_test.shape, y_test.shape)    # torch.Size([3, 1]) torch.Size([3, 1])

###################### Standard Scaling ######################
# 평균/표준편차는 train 에서만 구하고, test/pred 는 같은 값으로 변환
x_mean = torch.mean(x_train, dim=0)
x_std = torch.std(x_train, dim=0)
x_train = (x_train - x_mean) / x_std
x_test = (x_test - x_mean) / x_std
##############################################################


#2. 모델 구성
model = nn.Sequential(
    nn.Linear(1, 5),
    nn.Linear(5, 4),
    nn.Linear(4, 3),
    nn.Linear(3, 2),
    nn.Linear(2, 1),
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
    loss = train(model, criterion, optimizer, x_train, y_train)
    print("epoch: {}, loss: {}".format(epochs, loss))

#4. 평가, 예측
# loss = model.evaluate(x, y)
def evaluate(model, criterion, x, y):
    model.eval()    # 평가 모드

    with torch.no_grad():
        y_predict = model(x)
        loss2 = criterion(y, y_predict)

    return loss2.item()

last_loss = evaluate(model, criterion, x_test, y_test)
print("최종 loss : ", last_loss)

# [[11]] <-- 예측 해보기 (정답 근처: 11)

x_pred = (torch.Tensor([[11]]).to(DEVICE) - x_mean) / x_std
with torch.no_grad():
    result = model(x_pred)
print("[11]의 예측값 : ", result)
print("[11]의 예측값 : ", result.item())