import torch
import torch.nn as nn
from sklearn.datasets import load_diabetes
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

torch.manual_seed(1)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

#1. 데이터
x, y = load_diabetes(return_X_y=True)
x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.8, random_state=1)
scaler = StandardScaler().fit(x_train)

def to_tensor(array):
    return torch.tensor(array, dtype=torch.float32).to(DEVICE)

x_train = to_tensor(scaler.transform(x_train))
x_test = to_tensor(scaler.transform(x_test))
y_train = to_tensor(y_train).unsqueeze(1)                  # (353,) -> (353, 1)
print(x_train.shape, y_train.shape)

#2. 모델 구성
model = nn.Sequential(
    nn.Linear(10, 32), nn.ReLU(),
    nn.Linear(32, 16), nn.ReLU(),
    nn.Linear(16, 1),
).to(DEVICE)

#3. 컴파일, 훈련
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

def train_one_epoch(batch_size=32):
    model.train()
    total = 0
    order = torch.randperm(len(x_train), device=DEVICE)    # 순서를 섞는다
    for i in range(0, len(x_train), batch_size):
        index = order[i:i + batch_size]                    # 이번에 쓸 번호
        optimizer.zero_grad()
        loss = criterion(model(x_train[index]), y_train[index])
        loss.backward()
        optimizer.step()
        total += loss.item() * len(index)
    return total / len(x_train)

for epoch in range(1, 31):
    loss = train_one_epoch()
    if epoch % 10 == 0:
        print(f'epoch {epoch} / loss {loss:.1f}')

#4. 평가, 예측
model.eval()
with torch.no_grad():
    y_predict = model(x_test).squeeze().cpu().numpy()
print('R2 :', round(r2_score(y_test, y_predict), 4))
