import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split #트레인, 테스트를 잘라주는 기능이 들어있는 함수

#1. 데이터
x = np.array([1,2,3,4,5,6,7,8,9,10])
y = np.array([1,2,3,4,5,6,7,8,9,10])

#[검색] train과 test를 섞어서 7:3 나눈다
# 힌트: 사이킷런

x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    train_size=0.7,
    random_state=1004,
)

print('x_train : ', x_train)
print('x_test : ', x_test)
print('y_train : ', y_train)
print('y_test : ', y_test)

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')

x_train = torch.FloatTensor(x_train).unsqueeze(1).to(DEVICE)  # (7,) -> (7, 1)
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


#2. 모델구성
# model = Sequential()
# model.add(Dense(3,input_dim=1)) ... model.add(Dense(1))
model = nn.Sequential(
    nn.Linear(1, 3),
    nn.Linear(3, 3),
    nn.Linear(3, 3),
    nn.Linear(3, 3),
    nn.Linear(3, 1),
).to(DEVICE)


#3. 컴파일, 훈련
# model.compile(loss='mse', optimizer='adam')
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)  # keras adam 기본 lr = 0.001

# model.fit(x_train, y_train, epochs=1000, batch_size=2)
def train(model, criterion, optimizer, x, y, batch_size):
    model.train()

    perm = torch.randperm(len(x), device=x.device)  # keras fit 처럼 매 epoch 섞기
    total_loss = 0
    for i in range(0, len(x), batch_size):
        idx = perm[i:i+batch_size]
        x_batch, y_batch = x[idx], y[idx]

        optimizer.zero_grad()
        hypothesis = model(x_batch)
        loss = criterion(hypothesis, y_batch)
        loss.backward()     # 기울기 계산
        optimizer.step()    # 가중치 갱신

        total_loss += loss.item() * len(idx)

    return total_loss / len(x)  # epoch 평균 loss

epochs = 1000
for epoch in range(1, epochs+1):
    loss = train(model, criterion, optimizer, x_train, y_train, batch_size=2)
    print("epoch: {}, loss: {}".format(epoch, loss))


#4. 평가, 예측
# loss = model.evaluate(x_test, y_test)
def evaluate(model, criterion, x, y):
    model.eval()    # 평가 모드

    with torch.no_grad():
        y_predict = model(x)
        loss2 = criterion(y_predict, y)

    return loss2.item()

loss = evaluate(model, criterion, x_test, y_test)
print('loss = ', loss)

# result = model.predict(np.array([11]))
x_pred = (torch.Tensor([[11]]).to(DEVICE) - x_mean) / x_std
with torch.no_grad():
    result = model(x_pred)
print('11의 예측값 = ', result.item())
