import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')

#1. 데이터
datasets = load_wine()
x = datasets.data
y = datasets.target

x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    test_size=0.3,
    random_state=42,
    shuffle=True,
    stratify=y
)

# print(x_train.shape, y_train.shape)   # (124, 13) (124,)

# scaling
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

# to tensor
x_train = torch.tensor(x_train, dtype=torch.float32).to(DEVICE)
x_test = torch.tensor(x_test, dtype=torch.float32).to(DEVICE)
y_train = torch.tensor(y_train, dtype=torch.long).to(DEVICE)
y_test = torch.tensor(y_test, dtype=torch.long).to(DEVICE)

#2. 모델 구성
class Model(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.linear1 = nn.Linear(input_dim, 32)
        self.linear2 = nn.Linear(32, 16)
        self.linear3 = nn.Linear(16, output_dim)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.linear1(x)
        x = self.relu(x)
        x = self.linear2(x)
        x = self.relu(x)
        x = self.linear3(x)
        return x

model = Model(13, 3).to(DEVICE)

#3. 컴파일, 훈련
criterion = nn.CrossEntropyLoss()
optimizer= optim.SGD(model.parameters(), lr=0.01)

def train(model, criterion, optimizer, x, y):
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

#4. 평가,예측
def predict(model, criterion, x, y):
    model.eval()

    with torch.no_grad():
        y_pred = model(x)
        loss2 = criterion(y_pred, y)

    return loss2.item()

last_loss = predict(model, criterion, x_test, y_test)
print("최종 loss :", last_loss)

with torch.no_grad():
    y_pred = torch.argmax(model(x_test), dim=1).cpu().numpy()

y_test = y_test.cpu().numpy()

acc = accuracy_score(y_test, y_pred)
print("acc :", acc)

# Results
# epoch : 0, loss : 1.1380521059036255
# epoch : 1, loss : 1.1369349956512451
# ...
# epoch : 99, loss : 1.0455296039581299
# epoch : 100, loss : 1.044627070426941
# 최종 loss : 1.056654930114746
# acc : 0.7962962962962963