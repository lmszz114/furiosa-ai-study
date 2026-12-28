# 261203 복습 — PyTorch 실전: 역전파 손계산 · train_test_split · 미니배치 · 이진분류 · 회귀

> 앞부분(A)은 **순전파·역전파를 손으로 직접 계산**해, 코드의 `loss.backward()`·`optimizer.step()`이 내부에서 무엇을 하는지 원리로 확인한다. 뒷부분(B~D)은 그 원리를 실제 데이터에 적용한 PyTorch 실전 — `train_test_split`로 데이터를 나누고, 미니배치로 학습하며, **이진분류**(Sigmoid+BCELoss)와 **회귀**(MSE)를 돌린다.

## 목차
**A. 순전파·역전파 손계산**
1. 가중치 1개 (입력 1개)
2. 가중치 2개 (입력 2개)
**B. train_test_split · 미니배치** (torch09_2)
**C. 이진분류** (torch10: cancer·santander)
**D. 회귀** (torch11: california·diabetes)

---

# A. 순전파·역전파 손계산

신경망 학습 한 스텝은 **① 순전파(예측)→ ② 손실 계산 → ③ 역전파(각 가중치의 기울기 계산)→ ④ 갱신** 이다. 코드에서는 `model(x)`→`criterion`→`loss.backward()`→`optimizer.step()`이 이 네 단계이고, 아래는 그걸 **숫자로 직접** 풀어본 것이다. 공통 설정: 활성화 함수 없는 선형(`ŷ = Σ xw`), 손실 `L = (y - ŷ)²`, 갱신식 `w = w - lr·∂L/∂w`.

## 1. 가중치 1개 (입력 1개)

조건: `x=1, y=1, w₁=0.1, lr=0.1`

```
① 순전파   ŷ = x·w₁ = 1 × 0.1 = 0.1
② 손실     L = (y - ŷ)² = (1 - 0.1)² = 0.81
③ 역전파   ∂L/∂w₁ = 2(y - ŷ)·(-x) = -2 × 0.9 × 1 = -1.8
④ 갱신     w₁ = w₁ - lr·∂L/∂w₁ = 0.1 - 0.1×(-1.8) = 0.28
```
**→ w₁ = 0.28**

- `∂L/∂w₁` 유도: `L = (y - xw)²` 를 w로 미분하면 **겉미분 × 속미분** = `2(y - xw) × (-x)`. 여기에 값을 넣어 −1.8.
- 기울기가 **음수**라는 건 "w를 키우면 손실이 준다"는 뜻 → w가 0.1에서 0.28로 **커지는** 방향으로 이동(예측 0.1이 정답 1에 모자랐으니 맞는 방향).

## 2. 가중치 2개 (입력 2개)

조건: `x₁=1, x₂=2, y=1, w₁=0.1, w₂=0.1, lr=0.1`, 예측 `ŷ = x₁w₁ + x₂w₂`

```
① 순전파   ŷ = x₁w₁ + x₂w₂ = (1×0.1) + (2×0.1) = 0.3
② 손실     L = (y - ŷ)² = (1 - 0.3)² = 0.49
③ 역전파   (공통: y - ŷ = 0.7)
           ∂L/∂w₁ = 2(y-ŷ)·(-x₁) = -2 × 0.7 × 1 = -1.4
           ∂L/∂w₂ = 2(y-ŷ)·(-x₂) = -2 × 0.7 × 2 = -2.8
④ 갱신     w₁ = 0.1 - 0.1×(-1.4) = 0.24
           w₂ = 0.1 - 0.1×(-2.8) = 0.38
```
**→ w₁ = 0.24, w₂ = 0.38**

- **각 가중치의 미분엔 자기한테 연결된 입력(x)만 남는다.** w₂의 기울기(−2.8)가 w₁(−1.4)의 2배인 건 x₂=2가 x₁=1의 2배라서다 → **입력이 큰 가중치가 손실에 더 큰 영향**을 준다. 특성마다 값의 크기가 다르면 큰 특성의 가중치만 크게 움직이므로, 학습 전에 **스케일링**을 하는 이유가 된다.
- 검산: 갱신값으로 다시 예측하면 `ŷ = 1×0.24 + 2×0.38 = 1.0 = y` 로, 이 경우엔 한 스텝에 정답에 정확히 도달한다.
- **두 가중치를 동시에** 각자의 기울기로 갱신하는 것이, 아래 코드에서 `nn.Linear`가 여러 가중치를 `optimizer.step()` 한 번에 업데이트하는 바로 그 동작이다.

---

# B. train_test_split · 미니배치 (torch09_2)

어제 train/test를 손으로 잘랐던 것을, **sklearn `train_test_split`** 으로 섞어서 나누고, 학습을 **미니배치**로 바꿨다.

```python
from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.7, random_state=1004)   # 섞어서 7:3

model = nn.Sequential(nn.Linear(1,3), nn.Linear(3,3), ..., nn.Linear(3,1)).to(DEVICE)
optimizer = optim.Adam(model.parameters(), lr=0.001)   # Keras Adam 기본 lr

def train(model, criterion, optimizer, x, y, batch_size):
    model.train()
    perm = torch.randperm(len(x), device=x.device)   # ★ 매 epoch 데이터 섞기
    total_loss = 0
    for i in range(0, len(x), batch_size):           # ★ batch_size씩 끊어서
        idx = perm[i:i+batch_size]
        x_batch, y_batch = x[idx], y[idx]
        optimizer.zero_grad()
        loss = criterion(model(x_batch), y_batch)
        loss.backward(); optimizer.step()
        total_loss += loss.item() * len(idx)
    return total_loss / len(x)       # epoch 평균 loss
```

- **`train_test_split(..., train_size=0.7, random_state=1004)`**: 데이터를 **섞어서** train 70% / test 30%로 나눈다. `random_state`로 매번 같은 분할을 재현한다.
- **미니배치 학습**: 전체를 한 번에 넣지 않고 **`batch_size`씩 끊어** 여러 번 갱신한다. **`torch.randperm`** 으로 매 epoch 인덱스를 섞어(Keras `fit`의 `shuffle=True`에 해당), batch로 나눠 돈다. 데이터가 크면 이렇게 나눠야 메모리에 맞고 학습도 안정적이다.
- **`optim.Adam(lr=0.001)`**: Adam 옵티마이저(기본 학습률 0.001). SGD보다 수렴이 빠르고 안정적이라 실전에서 많이 쓴다.

---

# C. 이진분류 (torch10)

**이진분류(0/1 맞히기)** 의 PyTorch 구성. 실습은 **출력층 `Sigmoid` + 손실 `BCELoss`** 조합으로 했다. 실무에서는 둘을 합친 **`BCEWithLogitsLoss`** 를 권한다(아래 참고).

```python
#06_cancer: 유방암 데이터(특성 30개) / #07: 캐글 Santander(특성 200개) — 구조 동일
model = nn.Sequential(
    nn.Linear(30, 64), nn.ReLU(),     # 은닉층 + 활성화(ReLU)
    nn.Linear(64, 32), nn.ReLU(),
    nn.Linear(32, 32), nn.SiLU(),     # 다양한 활성화 혼용
    nn.Linear(32, 16),
    nn.Linear(16, 1),  nn.Sigmoid(),  # ★ 출력층: 1개 + Sigmoid(확률 0~1)
).to(DEVICE)

criterion = nn.BCELoss()              # ★ 이진분류 손실(Binary Cross Entropy)
optimizer = optim.Adam(model.parameters(), lr=0.01)
```

- **은닉층에 활성화 함수**(`nn.ReLU()`·`nn.SiLU()`)를 넣었다 — 어제 "선형층만 쌓으면 의미 없다"던 것을 실제로 해결. 비선형이 들어가야 깊은 신경망이 복잡한 패턴을 배운다.
- **출력층 `nn.Sigmoid()`**: 마지막 출력을 **0~1 확률**로 만든다(이진분류 출력). **`nn.BCELoss()`**(Binary Cross Entropy)와 짝으로 쓴다. (Keras의 `sigmoid` + `binary_crossentropy`에 대응)
- **권장: `nn.BCEWithLogitsLoss()`** — 출력층에서 `Sigmoid`를 빼고 이 손실을 쓴다. 손실 안에서 Sigmoid까지 계산한다. 따로 쓰면 모델이 아주 크게 틀렸을 때 Sigmoid 값이 정확히 1로 반올림돼 **기울기가 0**이 되고 학습이 멈춘다(정답 0, 출력 20일 때 직접 계산: 따로 쓰면 0.0, 합치면 1.0).
  ```python
  # 출력층: nn.Linear(16, 1) 로 끝낸다 (Sigmoid 없음)
  criterion = nn.BCEWithLogitsLoss()
  y_predict = (torch.sigmoid(model(x_test)) > 0.5).float()   # 확률이 필요할 때만 sigmoid
  ```
- (보충) 마지막 `Linear(32,16)`과 `Linear(16,1)` 사이에는 활성화가 없다. 두 선형층이 이어지면 하나의 선형층과 같으므로, 층을 늘린 효과를 보려면 사이에 `nn.ReLU()`를 넣는다(D의 회귀 모델도 같다).
- **정확도 평가**:
  ```python
  model.eval()
  with torch.no_grad():
      y_predict = (model(x_test) > 0.5).float()    # 확률 → 0.5 기준 0/1
  acc = accuracy_score(y_test.cpu().numpy(), y_predict.cpu().numpy())
  ```
  - **`(확률 > 0.5)`**: 시그모이드 확률을 0.5 기준으로 0/1 라벨로 바꾼다.
  - **`.cpu().numpy()`**: sklearn의 `accuracy_score`는 numpy를 받으므로, GPU 텐서를 **CPU로 옮겨(`cpu()`) numpy로 변환**한다. (GPU 텐서를 바로 넘기면 오류)
- 전처리는 `StandardScaler`로 `fit_transform`(train)·`transform`(test), 분류라 `train_test_split(..., stratify=y)`로 클래스 비율을 유지한다.

---

# D. 회귀 (torch11)

**회귀(연속값 예측)** 의 구성. 이진분류와 두 군데가 다르다: **출력층에 활성화 함수가 없고(linear), 손실은 `MSELoss`**, 평가는 `r2_score`.

```python
#02_california(특성 8개) / #03_diabetes(특성 10개) — 구조 동일
model = nn.Sequential(
    nn.Linear(8, 64), nn.ReLU(),
    nn.Linear(64, 32), nn.ReLU(),
    nn.Linear(32, 32), nn.SiLU(),
    nn.Linear(32, 16),
    nn.Linear(16, 1),          # ★ 출력층: 활성화 없음 (연속값 그대로)
).to(DEVICE)

criterion = nn.MSELoss()       # ★ 회귀 손실(평균제곱오차)
optimizer = optim.Adam(model.parameters(), lr=0.01)
...
model.eval()
with torch.no_grad():          # ★ 없으면 아래 .numpy()에서 RuntimeError
    y_predict = model(x_test)
r2 = r2_score(y_test.cpu().numpy(), y_predict.cpu().numpy())   # 결정계수
```

- **출력층에 Sigmoid를 안 붙인다**: 회귀는 집값·수치처럼 **범위 제한 없는 연속값**을 예측하므로 마지막을 그대로(선형) 내보낸다. 손실은 **`nn.MSELoss()`**(어제까지 쓰던 평균제곱오차).
- **`r2_score`(결정계수)**: 회귀 평가지표. 1에 가까울수록 좋다(분류의 정확도에 해당). 역시 `.cpu().numpy()`로 변환해 넣는다. 기울기를 기록 중인 텐서는 `Can't call numpy() on Tensor that requires grad` 오류가 나므로 **`no_grad` 안에서 예측**하거나 `.detach()`를 붙인다.
- 회귀는 클래스가 없으므로 `train_test_split`에 **`stratify`를 쓰지 않는다.**

**이진분류 vs 회귀 구성 비교**

| | 이진분류 | 회귀 |
|---|---|---|
| 출력층 | `Linear(.,1)` + **`Sigmoid`** | `Linear(.,1)` (활성화 없음) |
| 손실 | **`BCELoss`** (권장: Sigmoid를 빼고 `BCEWithLogitsLoss`) | **`MSELoss`** |
| 예측 후처리 | `(확률 > 0.5)` → 0/1 | 그대로 사용 |
| 평가지표 | `accuracy_score` | `r2_score` |
| split | `stratify=y` 사용 | `stratify` 미사용 |

---

## 한 줄 요약

> **역전파 손계산**: 학습 한 스텝은 순전파(`ŷ=Σxw`)→손실(`L=(y-ŷ)²`)→역전파(`∂L/∂w=2(y-ŷ)(-x)`)→갱신(`w=w-lr·∂L/∂w`)이고, 가중치 1개면 `w₁:0.1→0.28`, 입력 2개(x₁=1,x₂=2)면 각 미분에 자기 입력만 남아 `w₁:0.1→0.24, w₂:0.1→0.38`(입력 큰 쪽 기울기가 큼) — 이게 `loss.backward()`·`optimizer.step()`이 자동으로 하는 계산이다. **PyTorch 실전**: `train_test_split(train_size=0.7, random_state=, stratify=)`로 나누고 `StandardScaler`(fit는 train만), `torch.randperm`+`batch_size`로 미니배치 학습(Adam)한다. **이진분류**는 출력층 `Sigmoid`+`BCELoss`(권장은 Sigmoid를 뺀 `BCEWithLogitsLoss`), 예측은 `(확률>0.5)`로 0/1, `accuracy_score`로 평가하고, **회귀**는 출력층 활성화 없이 `MSELoss`, `r2_score`로 평가한다(둘 다 sklearn 지표엔 `.cpu().numpy()`로 변환해 넣는다). 은닉층엔 `nn.ReLU()`·`nn.SiLU()` 비선형을 넣어 깊은 신경망이 실제로 작동하게 했다.
