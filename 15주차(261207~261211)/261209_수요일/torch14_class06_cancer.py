# study 9-3 데이터 카피
# 9-2 카피

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')

#1. 데이터
datasets = load_breast_cancer()
x = datasets.data
y = datasets.target

x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    # train_size=0.7,
    test_size=0.3,  # 디폴트는 0.25. train_size와 합쳐서 1 이하인 건 문제 없지만 1 초과는 에러남.
    shuffle=True,   # 디폴트는 True
    random_state=42, # 지정 안하면 코드 실행될 때마다 train, test 리스트가 바뀜.
    stratify=y
)

# standard scaler
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

x_train = torch.tensor(x_train, dtype=torch.float32).to(DEVICE)
x_test = torch.tensor(x_test, dtype=torch.float32).to(DEVICE)
y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1).to(DEVICE)
y_test = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1).to(DEVICE)

# print("==================================================")
# print(x_train.dtype)
# print(x_train.shape, y_train.shape)
# print(x_test.size(), y_test.size())
# print(type(x_train))
# print("==================================================")
# ==================================================
# torch.float32
# torch.Size([398, 30]) torch.Size([398, 1])
# torch.Size([171, 30]) torch.Size([171, 1])
# <class 'torch.Tensor'>
# ==================================================

#2. 모델 구성
# model = nn.Sequential(
#     nn.Linear(30, 25),
#     nn.ReLU(),
#     nn.Linear(25, 20),
#     nn.ReLU(),
#     nn.Linear(20, 15),
#     nn.ReLU(),
#     nn.Linear(15, 10),
#     nn.ReLU(),
#     nn.Linear(10, 1),
#     nn.Sigmoid()
# ).to(DEVICE)

class Model(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.linear1 = nn.Linear(input_dim, 25)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(25, 20)
        self.linear3 = nn.Linear(20, 15)
        self.linear4 = nn.Linear(15, 10)
        self.linear5 = nn.Linear(10, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.linear1(x)
        x = self.relu(x)
        x = self.linear2(x)
        x = self.relu(x)
        x = self.linear3(x)
        x = self.relu(x)
        x = self.linear4(x)
        x = self.relu(x)
        x = self.linear5(x)
        x = self.sigmoid(x)
        return x

model = Model(30, 1).to(DEVICE)

#3. 컴파일, 훈련
criterion = nn.BCELoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

def train(model, criterion, optimizer, x, y):
    optimizer.zero_grad()

    hypothesis = model(x)

    loss = criterion(hypothesis, y)

    loss.backward()

    optimizer.step()

    return loss.item()

epochs = 100
for epoch in range(1, epochs+1):
    loss = train(model, criterion, optimizer, x_train, y_train)
    print(f"epochs : {epoch}, loss : {loss}")

#4. 평가, 예측
def predict(model, criterion, x, y):
    model.eval()

    with torch.no_grad():
        y_predict = model(x)
        loss2 = criterion(y_predict, y)

    return loss2.item()

last_loss = predict(model, criterion, x_test, y_test)
print("최종 loss :", last_loss)

with torch.no_grad():
    result = model(x_test).cpu().numpy()
    y_true = y_test.cpu().numpy()

acc = accuracy_score(y_true, np.round(result))
print("acc :", acc)

# Result
# epochs : 1, loss : 0.7227184772491455
# epochs : 2, loss : 0.7222645878791809
# epochs : 3, loss : 0.7218132615089417
# ...
# epochs : 99, loss : 0.6881112456321716
# epochs : 100, loss : 0.6878442764282227
# 최종 loss : 0.6892325282096863
# acc : 0.7076023391812866