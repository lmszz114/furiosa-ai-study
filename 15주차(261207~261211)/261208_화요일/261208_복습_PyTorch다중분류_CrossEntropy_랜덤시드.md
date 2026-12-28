# 261208 복습 — PyTorch 다중분류(CrossEntropyLoss) · 랜덤 시드 고정

> 어제 이진분류(0/1)에 이어 오늘은 **다중분류**(클래스 3개 이상)를 PyTorch로 다룬다. 핵심은 **출력층에 활성화 함수를 붙이지 않고 `CrossEntropyLoss`를 쓰는 것**(softmax가 손실 함수 안에 포함)과, 정답 라벨을 **정수(long)** 로 넣는 것이다. 뒤에는 결과를 매번 똑같이 재현하기 위한 **랜덤 시드 고정**을 정리한다.

## 목차
1. torch12 — 다중분류 (iris)
2. 이진분류 vs 다중분류 구성 비교
3. torch13 — 랜덤 시드 고정

---

## 1. torch12 — 다중분류 (iris)

iris는 붓꽃 품종을 맞히는 **3클래스 분류** 문제다(특성 4개, 클래스 0·1·2).

### 데이터 준비 — 라벨은 정수(long)

```python
x_train = torch.tensor(x_train, dtype=torch.float32).to(DEVICE)
y_train = torch.tensor(y_train, dtype=torch.long).to(DEVICE)   # ★ 다중분류 라벨은 정수(long)
y_test  = torch.tensor(y_test,  dtype=torch.long).to(DEVICE)
```

- **`dtype=torch.long`**: 다중분류 라벨은 `float`이 아니라 **정수(long)** 로 넣는다. `CrossEntropyLoss`가 "정답 클래스 번호"(0,1,2)를 정수로 받기 때문이다. (이진분류에서 `BCELoss`에 `float`을 넣던 것과 다르다.) 또 **원-핫 인코딩이 필요 없다** — 클래스 번호 그대로 넣으면 손실 함수가 알아서 처리한다.
- 전처리는 `StandardScaler`(train에 `fit_transform`, test에 `transform`), `train_test_split(..., stratify=y)`로 클래스 비율 유지.

### 모델 — 출력층에 활성화 함수 없음

```python
model = nn.Sequential(
    nn.Linear(4, 64), nn.ReLU(),
    nn.Linear(64, 32), nn.ReLU(),
    nn.Linear(32, 32), nn.ReLU(),
    nn.Linear(32, 16),
    nn.Linear(16, 3)       # ★ 클래스 3개 → 출력 3개, 활성화 함수 없음
).to(DEVICE)

criterion = nn.CrossEntropyLoss()   # ★ softmax가 이 안에 포함돼 있음
optimizer = optim.Adam(model.parameters(), lr=0.01)
```

- **출력 노드 수 = 클래스 수**(3개). 각 노드가 "그 클래스일 점수(logit)"를 낸다.
- **출력층에 Softmax를 붙이지 않는다**: `nn.CrossEntropyLoss`가 **내부에서 softmax(확률 변환) + 로그 손실을 함께** 계산한다. 그래서 모델은 softmax 전의 **원시 점수(logit)** 만 내보내면 된다. (어제 이진분류에서 출력층에 `nn.Sigmoid()`를 붙이고 `BCELoss`를 쓴 것과 대비 — 다중분류는 활성화를 빼고 `CrossEntropyLoss`에 맡긴다. 이진분류도 `BCEWithLogitsLoss`를 쓰면 똑같이 활성화를 뺀다.)
- **실수로 `Softmax`를 붙이면** 두 번 적용된다. 오류는 나지 않지만 loss가 충분히 내려가지 않고 기울기도 약해진다(iris로 해 보니 loss 0.05 → 0.58).
- **CrossEntropyLoss(교차 엔트로피)**: 다중분류의 표준 손실. "정답 클래스의 예측 확률이 낮을수록 손실이 크다"로, 정답을 높은 확률로 맞히도록 학습시킨다.

### 예측과 정확도 — argmax

```python
model.eval()
with torch.no_grad():
    y_predict = model(x_test)
print(y_predict[0])    # 예: tensor([-2.1, 0.3, 5.7]) ← 클래스별 점수 3개

y_predict = torch.argmax(y_predict, dim=1)   # ★ 가장 큰 점수의 '인덱스' = 예측 클래스

# 1) torch로 직접 정확도
acc = (y_predict == y_test).float().mean()
print("torch accuracy : {:.4f}".format(acc.item()))

# 2) sklearn accuracy_score
score = accuracy_score(y_test.cpu().numpy(), y_predict.cpu().numpy())
```

- **`torch.argmax(y_predict, dim=1)`**: 모델이 낸 클래스별 점수 3개 중 **가장 큰 값의 인덱스**를 고른다 → 그게 예측한 클래스 번호다. `dim=1`은 "각 샘플(행) 안에서" 최댓값 위치를 찾으라는 뜻. (이진분류에서 `확률 > 0.5`로 0/1을 정하던 것의 다중분류 버전.)
- **정확도 2가지**:
  - **torch 직접**: `(y_predict == y_test)`로 맞은 자리는 True(1)·틀린 자리는 False(0)의 텐서를 만들고, `.float().mean()`으로 평균 내면 정확도.
  - **sklearn `accuracy_score`**: numpy를 받으므로 `.cpu().numpy()`로 변환해 넣는다. 두 방법의 결과는 같다.

---

## 2. 이진분류 vs 다중분류 구성 비교

어제(이진)와 오늘(다중)의 차이를 정리하면 핵심이 한눈에 보인다.

| | 이진분류 (어제) | 다중분류 (오늘) |
|---|---|---|
| 출력 노드 수 | 1개 | **클래스 수**(iris=3) |
| 출력층 활성화 | **`Sigmoid`** | **없음**(logit 그대로) |
| 손실 함수 | **`BCELoss`** (권장: Sigmoid 없이 `BCEWithLogitsLoss`) | **`CrossEntropyLoss`**(softmax 내장) |
| 정답 라벨 dtype | `float32` | **`long`(정수)**, 원-핫 불필요 |
| 예측 후처리 | `확률 > 0.5` → 0/1 | **`argmax(dim=1)`** → 클래스 번호 |

- **기억 포인트**: 다중분류는 "**출력층 활성화 없음 + CrossEntropyLoss + long 라벨 + argmax**" 네 가지가 세트다. softmax를 손실 함수가 품고 있다는 게 가장 헷갈리는 부분이다.

---

## 3. torch13 — 랜덤 시드 고정

딥러닝은 **가중치 초기화·데이터 셔플 등에 난수**를 써서, 돌릴 때마다 결과(정확도·손실)가 조금씩 달라진다. **시드(seed)를 고정하면 매 실행 같은 난수가 나와 결과가 재현**된다(코드 비교·디버깅·성적 재현에 필수). torch13은 torch12와 내용이 같고 맨 위에 시드 고정만 추가한 것이다.

```python
import random
SEED = 333
random.seed(SEED)              # 파이썬 기본 random
np.random.seed(SEED)           # numpy 난수
torch.manual_seed(SEED)        # torch 난수 (CPU와 GPU 모두)
torch.cuda.manual_seed(SEED)   # torch (GPU) 난수 — 위 줄에 이미 포함돼 없어도 된다
```

- **난수를 쓰는 라이브러리마다 각각 시드를 박아야** 한다: 파이썬 `random`, `numpy`, `torch`. 하나라도 빠지면 그 부분은 여전히 매번 달라진다. 단 `torch.manual_seed`는 **모든 장치(CPU·GPU)** 의 시드를 한꺼번에 고정하므로 `torch.cuda.manual_seed`는 덧붙인 것이다.
- 같은 `SEED`로 고정하면, 가중치 초기값·셔플 순서가 매번 동일해져 **실행할 때마다 똑같은 결과**가 나온다. (케라스에서 하던 시드 고정과 같은 목적.)
- (참고) `train_test_split`의 `random_state`, 모델 설정 등 다른 난수 요소도 고정돼 있어야 완전히 같은 결과가 재현된다. GPU 연산은 일부 비결정적 요소가 남아 미세하게 달라질 수 있다.

---

## 한 줄 요약

> **다중분류(PyTorch)** 는 출력 노드를 **클래스 수**만큼 두고 **출력층에 활성화 함수를 붙이지 않으며**(softmax는 `nn.CrossEntropyLoss` 안에 포함), 정답 라벨은 **정수(`long`)** 로 넣는다(원-핫 불필요). 예측은 **`torch.argmax(출력, dim=1)`** 으로 클래스별 점수 중 최댓값 인덱스를 골라 클래스 번호를 얻고, 정확도는 `(pred==y).float().mean()` 또는 sklearn `accuracy_score`(`.cpu().numpy()` 변환)로 구한다. 이진분류(Sigmoid+BCELoss+float+`>0.5`)와의 차이를 "출력층 활성화 없음·CrossEntropyLoss·long·argmax" 네 가지로 기억한다. **랜덤 시드 고정**은 `random`·`numpy`·`torch` 각각에 시드를 박아(`torch.manual_seed`가 GPU까지 고정) 매 실행 결과를 재현하는 것으로, 코드 비교·디버깅에 필수다.
