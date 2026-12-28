import torch
import torch.nn as nn
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

#1. 데이터
x, y = load_iris(return_X_y=True)
x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.8, random_state=1, stratify=y)
scaler = StandardScaler().fit(x_train)
x_train = torch.tensor(scaler.transform(x_train), dtype=torch.float32)
x_test = torch.tensor(scaler.transform(x_test), dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)          # 종류 번호는 정수로
y_test = torch.tensor(y_test, dtype=torch.long)

def run(*last):
    torch.manual_seed(1)
    #2. 모델 구성
    model = nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 3), *last)
    #3. 컴파일, 훈련
    criterion = nn.CrossEntropyLoss()                      # softmax가 들어 있는 loss
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for epoch in range(100):
        optimizer.zero_grad()
        loss = criterion(model(x_train), y_train)
        loss.backward()
        optimizer.step()
    #4. 평가, 예측
    model.eval()
    with torch.no_grad():
        output = model(x_test)
    y_predict = torch.argmax(output, dim=1)                # 가장 큰 칸의 번호
    acc = (y_predict == y_test).float().mean().item()
    return loss.item(), acc, output[0]

loss, acc, first = run()
print(f'그대로       : loss {loss:.4f} / accuracy {acc:.4f}')
print('첫 샘플의 출력 :', first)
print('첫 샘플의 확률 :', torch.softmax(first, dim=0).numpy().round(4))
loss, acc, _ = run(nn.Softmax(dim=1))
print(f'Softmax 추가 : loss {loss:.4f} / accuracy {acc:.4f}')
