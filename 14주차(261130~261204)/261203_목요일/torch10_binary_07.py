import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch', torch.__version__, '사용 device:' , DEVICE)

#1. 데이터
# Kaggle Santander Customer Transaction Prediction
path = './_data/kaggle/santander/'
train_csv = pd.read_csv(path + 'train.csv', index_col=0)   # ID_code -> index
print(train_csv.shape)      # (200000, 201)

x = train_csv.drop(['target'], axis=1).values   # var_0 ~ var_199 (200개)
y = train_csv['target'].values
print(np.unique(y, return_counts=True))

x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    train_size=0.7,
    random_state=1004,
    stratify=y,
)
print(x_train.shape, x_test.shape)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

x_train = torch.tensor(x_train, dtype=torch.float32).to(DEVICE)
x_test = torch.tensor(x_test, dtype=torch.float32).to(DEVICE)
y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1).to(DEVICE)
y_test = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1).to(DEVICE)

print("=========================================")
print(x_train.dtype)
print(x_train.shape, y_train.shape)
print(x_test.size(), y_test.size())
print(type(x_train))
print("=========================================")
# =========================================
# torch.float32
# torch.Size([140000, 200]) torch.Size([140000, 1])
# torch.Size([60000, 200]) torch.Size([60000, 1])
# <class 'torch.Tensor'>
# =========================================

#2. 모델 구성
model = nn.Sequential(
    nn.Linear(200, 64),
    nn.ReLU(),
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Linear(32, 32),
    nn.SiLU(),
    nn.Linear(32, 16),
    nn.Linear(16, 1),
    nn.Sigmoid()
).to(DEVICE)

#3. 컴파일, 훈련
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

def train(model, criterion, optimizer, x, y):
    model.train()
    optimizer.zero_grad()
    hypothesis = model(x)
    loss = criterion(hypothesis, y) # loss=mse() 시그마(y-hypothesis)^2 / n
    loss.backward() # 기울기(gradient)값까지만 계산.
    optimizer.step() # 가중치 갱신이 들어감
    return loss.item()

epochs = 50
for epochs in range(1, epochs+1):
    loss = train(model, criterion, optimizer, x_train, y_train)
    print("epoch: {}, loss: {}".format(epochs, loss))

#4. 평가, 예측
# loss = model.evaluate(x, y)
def evaluate(model, criterion, x, y):
    model.eval()    # 평가 모드

    with torch.no_grad():
        y_predict = model(x)
        loss2 = criterion(y_predict, y)

    return loss2.item()

last_loss = evaluate(model, criterion, x_test, y_test)
print("최종 loss : ", last_loss)

# accuracy_score 사용해서 acc 출력해보기
model.eval()
with torch.no_grad():
    y_predict = model(x_test)
    y_predict = (y_predict > 0.5).float()   # 시그모이드 확률 → 0 / 1

acc = accuracy_score(y_test.cpu().numpy(), y_predict.cpu().numpy())
print("acc : ", acc)