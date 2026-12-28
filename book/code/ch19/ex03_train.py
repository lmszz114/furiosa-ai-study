import copy
import os
import joblib
import torch
import torch.nn as nn
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from bike_model import Model, load_bike

torch.manual_seed(1)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

#1. 데이터: 훈련 / 검증 / 평가
x_train, x_test, y_train, y_test = load_bike()
x_tr, x_val, y_tr, y_val = train_test_split(
    x_train, y_train, train_size=0.8, random_state=1)
scaler = StandardScaler().fit(x_tr)

def make_loader(x, y, shuffle=False):
    x = torch.tensor(scaler.transform(x), dtype=torch.float32)
    y = torch.tensor(y.to_numpy(), dtype=torch.float32).unsqueeze(1)
    return DataLoader(TensorDataset(x, y), batch_size=64, shuffle=shuffle)

train_loader = make_loader(x_tr, y_tr, shuffle=True)
val_loader, test_loader = make_loader(x_val, y_val), make_loader(x_test, y_test)

#2. 모델 구성
model = Model(x_tr.shape[1]).to(DEVICE)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.003)

#3. 훈련
def train():
    model.train()                                  # Dropout을 켠다
    for x, y in train_loader:
        x, y = x.to(DEVICE), y.to(DEVICE)          # 배치마다 장치로 옮긴다
        optimizer.zero_grad()
        criterion(model(x), y).backward()
        optimizer.step()

def predict(loader):
    model.eval()                                   # Dropout을 끈다
    with torch.no_grad():
        return torch.cat([model(x.to(DEVICE)).cpu() for x, _ in loader]).squeeze(1)

best, wait = float('inf'), 0
for epoch in range(1, 201):
    train()
    error = predict(val_loader).numpy() - y_val.to_numpy()
    val_loss = (error ** 2).mean()
    if val_loss < best:
        best, best_epoch, wait = val_loss, epoch, 0
        best_state = copy.deepcopy(model.state_dict())     # 좋은 순간을 복사
    else:
        wait += 1
        if wait == 15:                             # 15번 동안 나아지지 않으면 멈춘다
            break
model.load_state_dict(best_state)
print(f'멈춘 epoch {epoch} / 가장 좋은 epoch {best_epoch} / val_loss {best:.1f}')

#4. 평가, 저장
print('평가 R2 :', round(r2_score(y_test, predict(test_loader)), 4))
os.makedirs('./save', exist_ok=True)
torch.save(model.state_dict(), './save/bike.pt')
joblib.dump(scaler, './save/bike_scaler.joblib')
