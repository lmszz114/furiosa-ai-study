# 261214 복습 — PyTorch DataLoader·TensorDataset · Dropout

> 지금까지 미니배치를 `torch.randperm`으로 손수 잘라 돌렸는데, 오늘은 PyTorch의 표준 도구인 **`TensorDataset`(데이터 묶기) + `DataLoader`(배치로 꺼내기)** 로 이를 깔끔하게 바꾼다. 더해 과적합을 막는 **`Dropout`** 을 모델에 넣는다. 데이터셋은 유방암(cancer) 이진분류이고, 모델은 어제 배운 `nn.Module` 클래스 방식이다.

## 목차
1. TensorDataset — x·y 묶기
2. DataLoader — 배치 정의·순회
3. 배치 단위 학습 루프
4. 배치 단위 평가 (torch.cat)
5. Dropout — 과적합 방지

---

## 1. TensorDataset — x·y 묶기

**`TensorDataset`은 입력(x)과 정답(y) 텐서를 하나로 묶어** "샘플 = (x행, y행)" 형태의 데이터셋으로 만든다.

```python
from torch.utils.data import TensorDataset, DataLoader

# 먼저 텐서로 (이진분류라 y는 unsqueeze(1)로 (N,1))
x_train = torch.FloatTensor(x_train).to(DEVICE)
y_train = torch.FloatTensor(y_train).unsqueeze(1).to(DEVICE)

train_set = TensorDataset(x_train, y_train)   # x, y 합치기
test_set  = TensorDataset(x_test, y_test)

# 확인
len(train_set)   # 398  (샘플 수)
train_set[0]     # (tensor([...30개 특성...]), tensor([0.]))  ← (x행, y행) 쌍
```

- **`TensorDataset(x, y)`**: x와 y를 **행 단위로 짝지어** 묶는다. `train_set[0]`은 첫 샘플의 `(특성, 정답)` 쌍이다. 이렇게 묶어두면 다음 단계(DataLoader)에서 배치로 자를 때 x와 y가 항상 같이 움직인다(짝이 어긋나지 않음).

## 2. DataLoader — 배치 정의·순회

**`DataLoader`는 데이터셋을 정해진 배치 크기로 잘라, 하나씩 꺼내 쓸 수 있게** 해준다.

```python
train_loader = DataLoader(train_set, 100, shuffle=True)    # 배치 100, 매 epoch 섞기
test_loader  = DataLoader(test_set, 100, shuffle=False)    # 평가는 섞을 필요 없음

len(train_loader)   # 4  ← 398개를 100씩 → 배치 4개(100,100,100,98)
```

- **`DataLoader(dataset, batch_size, shuffle)`**: 데이터셋을 `batch_size`씩 묶은 **순회 가능한(iterable) 객체**를 만든다. **`shuffle=True`** 면 매 epoch마다 순서를 섞는다(학습용). 평가용은 섞을 이유가 없어 `shuffle=False`. 특히 예측만 모아 원래 `y_test`와 비교할 때 섞으면 짝이 어긋난다.
- **`len(train_loader)`** 는 배치 개수(398÷100 → 4개). 이전에 `randperm`+슬라이싱으로 손수 하던 미니배치 나누기를 **DataLoader가 대신** 해준다 — 이게 PyTorch 표준 방식이다.
- `for x_batch, y_batch in train_loader:` 처럼 돌리면 배치가 `(x묶음, y묶음)`으로 하나씩 나온다. (참고로 한 개만 꺼내 보려면 `next(iter(train_loader))`. 예전 `iterator.next()`는 파이썬 버전이 올라가며 없어져 `next(iterator)`를 쓴다.)

## 3. 배치 단위 학습 루프

학습 함수가 **데이터 대신 `loader`를 받아**, 그 안에서 배치를 돌며 학습한다.

```python
def train(model, criterion, optimizer, loader):
    model.train()                         # 훈련 모드 (Dropout 활성화)
    total_loss = 0
    for x_batch, y_batch in loader:       # ★ 배치 하나씩 꺼내서
        optimizer.zero_grad()
        hypothesis = model(x_batch)       # 순전파
        loss = criterion(hypothesis, y_batch)
        loss.backward()                   # 기울기 계산
        optimizer.step()                  # 가중치 갱신
        total_loss += loss.item()
    return total_loss / len(loader)       # 배치 평균 loss (근삿값, 아래 참고)

for epoch in range(1, 101):
    loss = train(model, criterion, optimizer, train_loader)
```

- **`for x_batch, y_batch in loader`**: 한 epoch 동안 배치를 차례로 꺼내 각 배치마다 `zero_grad→forward→loss→backward→step`을 수행한다. 한 epoch = 전체 데이터를 배치 수만큼 나눠 여러 번 갱신.
- **`total_loss / len(loader)`**: 배치별 loss를 더해 배치 수로 나눠 **그 epoch의 평균 loss**를 낸다(배치가 4개면 4로 나눔). 다만 마지막 배치의 크기가 다르면 **정확한 평균이 아니다.** 평가 데이터 171개를 100개씩 나누면 71개짜리 배치가 100개짜리와 같은 무게로 더해진다. 정확히 구하려면 개수를 곱해 더한 뒤 전체 개수로 나눈다(12/3에 직접 만든 미니배치 코드가 이 방식이다).
  ```python
  total_loss += loss.item() * len(x_batch)
  return total_loss / len(loader.dataset)
  ```

## 4. 배치 단위 평가 (torch.cat)

평가도 loader로 배치를 돌되, 정확도 계산을 위해 **배치별 예측을 모아 하나로 합친다.**

```python
def evaluate(model, criterion, loader):
    model.eval()                          # 평가 모드 (Dropout 비활성화)
    total_loss = 0
    y_pred, y_true = [], []
    with torch.no_grad():
        for x_batch, y_batch in loader:
            y_predict = model(x_batch)
            total_loss += criterion(y_predict, y_batch).item()
            y_pred.append(y_predict)      # 배치별 예측 쌓기
            y_true.append(y_batch)
    y_pred = torch.cat(y_pred, dim=0).cpu().numpy()   # ★ 배치들을 세로로 이어붙이기
    y_true = torch.cat(y_true, dim=0).cpu().numpy()
    return total_loss / len(loader), y_pred, y_true

last_loss, y_pred, y_true = evaluate(model, criterion, test_loader)
y_pred = np.round(y_pred)                 # 시그모이드 확률 → 0/1 (0.5 반올림)
acc = accuracy_score(y_true, y_pred)      # 약 0.97
```

- **`torch.cat(리스트, dim=0)`**: 배치별로 나온 예측 텐서들을 **세로(행 방향)로 이어붙여** 전체 예측을 하나로 만든다. 그래야 `accuracy_score`에 전체를 한 번에 넣을 수 있다.
- 이진분류라 예측은 **`np.round`**(0.5 기준 반올림)로 0/1로 바꾼다. 결과 정확도 약 **0.97**.

## 5. Dropout — 과적합 방지

**`Dropout`은 학습 중 뉴런 일부를 무작위로 꺼서**, 모델이 특정 뉴런에 과하게 의존하지 않게 만드는 **과적합 방지(규제)** 기법이다.

```python
class Model(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.linear1 = nn.Linear(input_dim, 64)
        self.linear2 = nn.Linear(64, 32)
        self.linear3 = nn.Linear(32, 16)
        self.linear4 = nn.Linear(16, 8)
        self.linear5 = nn.Linear(8, output_dim)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
        self.dropout = nn.Dropout(0.2)     # ★ 20% 꺼기

    def forward(self, x):
        x = self.relu(self.linear1(x))
        x = self.relu(self.linear2(x))
        x = self.dropout(x)                # ★ 층 사이에 삽입
        x = self.relu(self.linear3(x))
        x = self.linear4(x)
        x = self.linear5(x)
        x = self.sigmoid(x)                # 이진분류 출력
        return x
```

- **`nn.Dropout(0.2)`**: 학습할 때 그 지점의 뉴런 출력 중 **20%를 무작위로 0으로** 만든다. 매번 다른 뉴런이 꺼지므로, 모델이 몇몇 뉴런에만 의존하지 못하고 **더 일반화된 특징**을 배운다(과적합↓). 남은 출력은 `1/(1-0.2)=1.25`배로 키워 전체 크기를 맞춘다.
- **`model.train()` ↔ `model.eval()` 이 중요한 이유**: Dropout은 **학습할 때만** 작동하고 **평가·예측 때는 꺼져야** 한다(모든 뉴런을 다 써서 안정적으로 예측). `model.train()`이면 Dropout이 켜지고 `model.eval()`이면 자동으로 꺼진다 — 그래서 train/evaluate 함수에서 모드를 반드시 전환한다. (BatchNormalization도 같은 이유로 모드에 따라 동작이 다르다.)

---

## 한 줄 요약

> **`TensorDataset(x, y)`** 로 입력·정답을 행 단위로 묶고, **`DataLoader(dataset, batch_size, shuffle)`** 로 배치 단위로 꺼내 쓴다(`len(loader)`=배치 수, `shuffle=True`는 학습용) — 이전에 `randperm`으로 손수 하던 미니배치를 대신하는 PyTorch 표준이다. 학습·평가 함수는 `loader`를 받아 **`for x_batch, y_batch in loader`** 로 배치를 돌며, 학습은 배치마다 `zero_grad→forward→backward→step` 후 `total_loss/len(loader)`로 평균 loss를 내고(배치 크기가 다르면 개수로 가중해야 정확), 평가는 배치별 예측을 **`torch.cat(..., dim=0)`** 으로 합쳐 `accuracy_score`에 넣는다(이진분류는 `np.round`로 0/1). **`nn.Dropout(0.2)`** 는 학습 중 뉴런 20%를 무작위로 꺼 과적합을 막는 규제로, `model.train()`에서만 작동하고 `model.eval()`에서 자동 비활성화되므로 모드 전환이 필수다. `no_grad()`는 기울기 기록만 끄고 Dropout은 끄지 않으므로 평가할 때는 `eval()`과 `no_grad()`를 둘 다 쓴다.
