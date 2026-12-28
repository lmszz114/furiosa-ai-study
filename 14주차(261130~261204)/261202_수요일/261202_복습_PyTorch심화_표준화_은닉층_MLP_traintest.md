# 261202 복습 — PyTorch 심화: 표준화 · no_grad · 은닉층 · MLP · train/test 분리

> 어제까지의 PyTorch 선형회귀 틀에 다섯 가지를 더해 실전에 가깝게 만든다. ① **표준화(Standard Scaling)** 로 입력 스케일 맞추기, ② **`requires_grad`/`no_grad`** 로 미분 추적을 직접 제어, ③ **`nn.Sequential`** 로 은닉층 쌓기, ④ **MLP**로 다중 입력·다중 출력 다루기(shape 관리가 핵심), ⑤ **train/test 분리** 와 올바른 스케일링 원칙.

## 목차
1. torch05 — 표준화(Standard Scaling)
2. torch06 — `requires_grad`와 `no_grad`
3. torch07 — 은닉층 쌓기(`nn.Sequential`)
4. torch08 — MLP: 다중 입력/출력 (mlp1·mlp2·mlp3)
5. torch09 — train/test 분리와 스케일링 원칙

---

## 1. torch05 — 표준화(Standard Scaling)

어제 학습 루프에 **입력 표준화**를 추가했다. **표준화는 데이터를 "평균 0, 표준편차 1"로 바꾸는** 전처리로, 특성 간 값 범위가 다를 때 학습을 안정·가속한다. sklearn의 `StandardScaler`가 하는 일을 직접 수식으로 쓴 것이다(나누는 값만 아주 조금 다르다. 아래 참고).

```python
###################### Standard Scaling ######################
x_mean = torch.mean(x)
x_std = torch.std(x)
x = (x - x_mean) / x_std      # (값 - 평균) / 표준편차
##############################################################
```

- **`(x - 평균) / 표준편차`**: 표준화 공식. 결과는 평균 0, 표준편차 1 근처로 모인다.
- **`torch.mean()` / `torch.std()`**: 텐서의 평균·표준편차를 구하는 함수. 입력 분포를 고르게 맞춰, 경사하강이 더 잘 수렴하도록 돕는다.
- **`StandardScaler`와의 차이**: `torch.std`는 기본으로 **n-1**로 나누고 `StandardScaler`는 **n**으로 나눈다. `[1, 2, 3]`을 표준화하면 torch는 `[-1, 0, 1]`, sklearn은 `[-1.2247, 0, 1.2247]`이다. 데이터가 많으면 차이는 무시할 만하다. 똑같이 맞추려면 `torch.std(x, correction=0)`을 쓴다.
- 나머지(모델·학습 루프·평가·예측)는 어제 `torch04_2`와 동일하다.

---

## 2. torch06 — `requires_grad`와 `no_grad`

PyTorch의 **자동 미분**이 어떻게 켜지고 꺼지는지를 작은 예제로 본다.

```python
import torch
x = torch.tensor(2.0)
w = torch.tensor(3.0, requires_grad=True)   # 이 값에 대한 기울기를 추적
b = torch.tensor(1.0, requires_grad=True)

y1 = x * w + b
print(y1)          # tensor(7., grad_fn=<AddBackward0>)  ← grad_fn 있음(추적 중)

with torch.no_grad():
    y2 = x * w + b
    print(y2)      # tensor(7.)  ← grad_fn 없음(추적 안 함)
```

- **`requires_grad=True`**: 그 텐서를 "학습 대상"으로 표시한다. 이 텐서가 들어간 연산은 **계산 과정을 기록**해 두었다가 `backward()` 때 기울기를 계산한다. 모델의 가중치(`w`·`b`)가 바로 이 상태다.
- **`grad_fn`**: 텐서가 어떤 연산으로 만들어졌는지의 기록(미분 추적의 흔적). `requires_grad` 텐서로 계산하면 결과에 `grad_fn`이 붙는다.
- **`with torch.no_grad():`**: 이 블록 안에서는 **기록을 하지 않는다**(결과에 `grad_fn` 없음). 학습이 끝난 뒤 **평가·예측**처럼 기울기가 필요 없을 때 쓰면, 불필요한 기록을 안 해 **메모리·속도를 아낀다.** (어제 `evaluate`에서 쓴 이유가 이것)

---

## 3. torch07 — 은닉층 쌓기(`nn.Sequential`)

지금까지 `nn.Linear(1,1)` 한 층이었던 모델을, **`nn.Sequential`로 여러 층을 쌓아** 깊게 만든다. Keras의 `Sequential`에 `Dense`를 여러 번 `add`하는 것과 같다.

```python
model = nn.Sequential(
    nn.Linear(1, 5),   # 입력 1 → 5
    nn.Linear(5, 4),   # 5 → 4
    nn.Linear(4, 3),   # 4 → 3
    nn.Linear(3, 2),   # 3 → 2
    nn.Linear(2, 1),   # 2 → 출력 1
).to(DEVICE)
```

- **`nn.Sequential(층1, 층2, ...)`**: 층을 순서대로 연결한 모델. **앞 층의 출력 수 = 다음 층의 입력 수**로 맞춰야 한다(`Linear(1,5)` → `Linear(5,4)` → ...). 이 연결이 어긋나면 shape 오류가 난다.
- (보충) 이 모델은 층 사이에 **활성화 함수(ReLU 등)가 없다.** 선형층(`Linear`)만 쌓으면 아무리 깊어도 **결국 하나의 선형 변환과 같아서**(지난 XOR 수업의 교훈), 깊이의 효과가 없다. 실제로 성능을 내려면 층 사이에 `nn.ReLU()` 같은 비선형을 넣어야 한다. 여기서는 **`Sequential`로 층을 쌓는 구조 자체**를 익히는 단계다.

---

## 4. torch08 — MLP: 다중 입력/출력

**MLP(다층 퍼셉트론)** 로 입력·출력이 여러 개인 경우를 다룬다. 핵심은 **데이터 shape을 `(샘플 수, 특성 수)`로 맞추고, 모델의 첫 층 입력 수·마지막 층 출력 수를 거기에 맞추는 것**이다.

### mlp1 — 다중 입력(3) → 1 출력

```python
x = np.array([[1..10], [1.0..1.3], [9..0]])   # (3, 10): 3개 특성이 행으로
x = torch.FloatTensor(x.T).to(DEVICE)          # ★ .T로 (10, 3): 행=샘플, 열=특성
y = torch.FloatTensor(y).unsqueeze(1).to(DEVICE)   # (10, 1)

x_mean = torch.mean(x, dim=0)   # ★ dim=0: 열(특성)별 평균
x_std  = torch.std(x, dim=0)    #    특성마다 따로 표준화
x = (x - x_mean) / x_std

model = nn.Sequential(nn.Linear(3,5), ..., nn.Linear(2,1)).to(DEVICE)  # 첫 입력 3

# 예측: 입력도 같은 평균/표준편차로 변환해야 함
x_pred = (torch.Tensor([[10, 1.3, 0]]).to(DEVICE) - x_mean) / x_std
```

- **`.T`(전치)**: 데이터가 `(특성, 샘플)`로 돼 있으면 **`(샘플, 특성)`** 으로 뒤집는다. PyTorch 모델은 **첫 차원이 샘플**이어야 한다.
- **`dim=0`**: 표준화를 **열(특성)별로** 한다. 특성마다 값 범위가 다르므로 각 열의 평균·표준편차로 따로 맞춘다.
- **예측 입력도 같은 `x_mean`·`x_std`로 변환**: 학습 때와 다른 기준으로 스케일하면 안 된다(아래 5번 원칙과 같은 맥락).

### mlp2 — 다중 입력(3) → 다중 출력(2)

```python
y = torch.FloatTensor(y).to(DEVICE)      # (10, 2) — 이미 2열이라 unsqueeze 불필요
model = nn.Sequential(..., nn.Linear(2, 2)).to(DEVICE)   # ★ 마지막 출력 2
...
print(result.tolist())   # 출력이 2개라 .item() 대신 .tolist()
```

- **출력이 여러 개**면 마지막 층을 `nn.Linear(..., 2)`로 둔다(출력 수 = y의 열 수). y가 이미 `(10,2)`면 `unsqueeze`가 필요 없다.
- **`.item()`은 값이 하나일 때만** 쓴다. 출력이 여러 개면 **`.tolist()`**(리스트로) 또는 `.squeeze().tolist()`로 꺼낸다.

### mlp3 — 1 입력 → 다중 출력(3)

```python
x = torch.FloatTensor(x).unsqueeze(1).to(DEVICE)   # (10,) → (10, 1)
y = torch.FloatTensor(y).to(DEVICE)                # (10, 3)
model = nn.Sequential(nn.Linear(1,5), ..., nn.Linear(2,3)).to(DEVICE)   # 입력 1, 출력 3
print(result.squeeze().tolist())   # (1,3) → squeeze로 군더더기 차원 제거 후 리스트
```

- **`unsqueeze(1)`**: 특성이 1개면 `(10,)`을 `(10,1)`로 만들어 2차원을 맞춘다. **`squeeze()`** 는 반대로 크기 1인 차원을 없앤다(`(1,3)`→`(3,)`).

**shape 요약**

| 파일 | 입력 특성 | 출력 수 | x shape | 첫·끝 층 | 결과 추출 |
|---|---|---|---|---|---|
| mlp1 | 3 | 1 | (10, 3) | `Linear(3,5)`…`Linear(2,1)` | `.item()` |
| mlp2 | 3 | 2 | (10, 3) | …`Linear(2,2)` | `.tolist()` |
| mlp3 | 1 | 3 | (10, 1) | `Linear(1,5)`…`Linear(2,3)` | `.squeeze().tolist()` |

---

## 5. torch09 — train/test 분리와 스케일링 원칙

데이터를 **학습용(train)과 평가용(test)으로 나눠**, train으로 학습하고 test로 평가한다. 여기서 **스케일링을 어디 기준으로 하느냐**가 중요하다.

```python
x_train = np.array([1,2,3,4,5,6,7]); x_test = np.array([8,9,10])   # 직접 분리
...
###################### Standard Scaling ######################
# 평균/표준편차는 train 에서만 구하고, test/pred 는 같은 값으로 변환
x_mean = torch.mean(x_train, dim=0)
x_std  = torch.std(x_train, dim=0)
x_train = (x_train - x_mean) / x_std    # train으로 구한 기준으로
x_test  = (x_test  - x_mean) / x_std    # test도 '같은' 기준으로 변환
##############################################################

# 학습은 train, 평가는 test, 예측 입력도 같은 기준으로
loss = train(model, criterion, optimizer, x_train, y_train)
last_loss = evaluate(model, criterion, x_test, y_test)
x_pred = (torch.Tensor([[11]]).to(DEVICE) - x_mean) / x_std
```

- **스케일링 기준은 train에서만 구한다**: 평균·표준편차를 **train 데이터로만** 계산하고, **test·예측에는 그 값을 그대로 적용**한다. test의 분포를 미리 반영하면 **데이터 누수(leakage)** 가 되어 평가가 부풀려진다. (어제 sklearn에서 `scaler.fit`은 train에만, test는 `transform`만 한 것과 정확히 같은 원칙.)
- **역할 분리**: `train()`에는 `x_train`, `evaluate()`에는 `x_test`를 넣는다. 학습에 쓰지 않은 데이터로 평가해야 **진짜 일반화 성능**을 안다.
- 예측 입력(`[[11]]`)도 **같은 `x_mean`·`x_std`로 변환**해야 모델이 학습한 스케일과 일치한다.

---

## 한 줄 요약

> PyTorch 선형회귀를 실전에 가깝게 확장했다. **표준화**는 `(x - torch.mean) / torch.std`로 평균0·분산1을 만들어(특성별은 `dim=0`) 학습을 안정시킨다. **`requires_grad=True`** 는 그 텐서의 미분을 추적(결과에 `grad_fn`)하고 **`with torch.no_grad()`** 는 추적을 꺼 평가·예측에서 메모리·속도를 아낀다. **`nn.Sequential`** 로 `Linear` 층을 쌓아 깊게 만들되(앞 층 출력=다음 층 입력), 사이에 활성화가 없으면 선형과 같으므로 실제론 `ReLU` 등이 필요하다. **MLP**는 입력을 `(샘플, 특성)` shape으로(`unsqueeze`·`.T`) 맞추고 첫 층 입력 수·마지막 층 출력 수를 데이터에 맞추며, 출력이 여럿이면 `.item()` 대신 `.tolist()`를 쓴다. **train/test 분리** 에서는 스케일링 평균·표준편차를 **train에서만 구해 test·예측에 동일 적용**(데이터 누수 방지)하고, 학습은 train·평가는 test로 수행한다.
