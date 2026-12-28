import torch
import torch.nn as nn
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

torch.manual_seed(1)

#1. 데이터
x, y = load_breast_cancer(return_X_y=True)
x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.8, random_state=1, stratify=y)
scaler = StandardScaler().fit(x_train)
x_train = torch.tensor(scaler.transform(x_train), dtype=torch.float32)
x_test = torch.tensor(scaler.transform(x_test), dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
y_test = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)

#2. 모델 구성: 마지막에 Sigmoid를 붙이지 않는다
model = nn.Sequential(nn.Linear(30, 32), nn.ReLU(), nn.Linear(32, 1))

#3. 컴파일, 훈련
criterion = nn.BCEWithLogitsLoss()                 # Sigmoid가 들어 있는 loss
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
for epoch in range(50):
    optimizer.zero_grad()
    loss = criterion(model(x_train), y_train)
    loss.backward()
    optimizer.step()

#4. 평가, 예측
model.eval()
with torch.no_grad():
    logit = model(x_test)
    probability = torch.sigmoid(logit)             # 확률이 필요할 때 씌운다
print('출력 :', logit[:3].squeeze(), '\n확률 :', probability[:3].squeeze())
y_predict = (probability > 0.5).float()
print('accuracy :', round((y_predict == y_test).float().mean().item(), 4))
