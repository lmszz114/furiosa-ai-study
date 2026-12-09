import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.model_selection import train_test_split
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import numpy as np

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print(f"torch : {torch.__version__}, 사용 DEVICE : {DEVICE}")   # torch : 2.15.0+cu132, 사용 DEVICE : cuda

#1. 데이터
datasets = load_iris()
x = datasets.data
y = datasets.target

x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    test_size=0.3,
    shuffle=True,
    random_state=42,
    stratify=y
)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

x_train = torch.tensor(x_train, dtype=torch.float32).to(DEVICE)
x_test = torch.tensor(x_test, dtype=torch.float32).to(DEVICE)
y_train = torch.tensor(y_train, dtype=torch.long).to(DEVICE)
y_test = torch.tensor(y_test, dtype=torch.long).to(DEVICE)

# print(x_train.size())
# print(y_train.size())

#2. 모델구성
# model = nn.Sequential(
#     nn.Linear(4, 64),
#     nn.ReLU(),
#     nn.Linear(64, 32),
#     nn.LeakyReLU(),
#     nn.Linear(32, 16),
#     nn.Linear(16, 3),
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
        self.linear3 = nn.Linear(32, 16)
        self.linear4 = nn.Linear(16, 3)

    # NotImplementedError: Module [Model] is missing the required "forward" function
    # 떠서 추가
    def forward(self, x):
        x = self.linear1(x)
        x = self.relu(x)
        x = self.linear2(x)
        x = self.leakyrelu(x)
        x = self.linear3(x)
        x = self.linear4(x)
        return(x)

model = Model(4, 3).to(DEVICE)

#3. 컴파일, 훈련
criterion = nn.CrossEntropyLoss()   # sparse categorical cross entropy + softmax + unsqueeze 해줘서 안 해도 됨.
optimizer = optim.SGD(model.parameters(), lr=0.01)

def train(model, criterion, optimizer, x, y):
    # model.train()
    optimizer.zero_grad()

    hypothesis = model(x)

    loss = criterion(hypothesis, y)

    loss.backward()

    optimizer.step()

    return loss.item()

epochs = 100
for epoch in range(epochs + 1):
    loss = train(model, criterion, optimizer, x_train, y_train)
    print(f"epoch : {epoch}, loss : {loss}")

#4. 평가, 예측
def predict(model, criterion, x, y):
    model.eval()

    with torch.no_grad():
        y_pred = model(x)
        loss2 = criterion(y_pred, y)

    return loss2.item()

last_loss = predict(model, criterion, x_test, y_test)
print("최종 loss :", last_loss)


with torch.no_grad():
    y_pred = model(x_test)
    y_pred = torch.argmax(y_pred, dim=1)

y_pred = y_pred.cpu().numpy()
y_test = y_test.cpu().numpy()

acc = accuracy_score(y_test, y_pred)
print("acc :", acc)

# Results
# torch : 2.15.0+cu132, 사용 DEVICE : cuda
# epoch : 0, loss : 1.1166489124298096
# epoch : 1, loss : 1.1150014400482178
# ...
# epoch : 99, loss : 0.9082534313201904
# epoch : 100, loss : 0.9051299095153809
# 최종 loss : 0.928128719329834
# acc : 0.8666666666666667