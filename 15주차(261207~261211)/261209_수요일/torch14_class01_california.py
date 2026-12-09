import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
import numpy as np

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')

#1. 데이터
datasets = fetch_california_housing()
x = datasets.data
y = datasets.target

x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    test_size=0.3,
    random_state=42
)

# standard scaling
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

# tensor
x_train = torch.tensor(x_train, dtype=torch.float32).to(DEVICE)
x_test = torch.tensor(x_test, dtype=torch.float32).to(DEVICE)
y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1).to(DEVICE)
y_test = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1).to(DEVICE)

#2. 모델 구성
# model = nn.Sequential(
#     nn.Linear(8, 5),
#     nn.ReLU(),
#     nn.Linear(5, 2),
#     nn.LeakyReLU(),
#     nn.Linear(2, 1)
# ).to(DEVICE)

# def model(input_dim, output_dim):
class Model(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        # super(Model, self).__init__()
        self.linear1 = nn.Linear(input_dim, 64)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(64, 32)
        self.leakyrelu = nn.LeakyReLU()
        self.linear3 = nn.Linear(32, 32)
        self.dropout = nn.Dropout(0.2)
        self.linear4 = nn.Linear(32, 16)
        self.linear5 = nn.Linear(16, output_dim)
        print("Model 클래스 내 print문")

    # NotImplementedError: Module [Model] is missing the required "forward" function
    # 떠서 추가
    def forward(self, x):
        x = self.linear1(x)
        x = self.relu(x)
        x = self.linear2(x)
        x = self.leakyrelu(x)
        x = self.linear3(x)
        x = self.dropout(x)
        x = self.linear4(x)
        x = self.linear5(x)
        return(x)
    

model = Model(8, 1).to(DEVICE)

#3. 컴파일, 훈련
criterion = nn.MSELoss()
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
    print(f"epoch : {epoch}, loss : {loss}")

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
    y_pred = model(x_test).cpu().numpy()
    y_true = y_test.cpu().numpy()

r2 = r2_score(y_true, y_pred)
print("r2 :", r2)

# Results
# Model 클래스 내 print문
# epoch : 1, loss : 6.659139633178711
# epoch : 2, loss : 6.194484710693359
# # ...
# epoch : 99, loss : 0.7527165412902832
# epoch : 100, loss : 0.7458328008651733
# 최종 loss : 0.705932080745697
# r2 : 0.462163507938385