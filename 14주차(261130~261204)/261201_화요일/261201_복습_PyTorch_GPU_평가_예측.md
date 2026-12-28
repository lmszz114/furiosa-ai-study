# 261201 복습 — PyTorch 선형회귀: GPU · 평가 · 예측

> 어제 만든 선형회귀 학습 루프(torch04_1)에 **① GPU로 올리기(`.to(DEVICE)`), ② 평가 단계(`model.eval()` + `torch.no_grad()`), ③ 새 값 예측** 을 더한 확장판이다. Keras의 `model.evaluate`·`model.predict`에 해당하는 부분을 PyTorch에서 직접 구현한다. 더해, 어제 WSL(리눅스 우분투)에 설치한 데 이어 **Windows에 직접 PyTorch를 설치하는 방법**도 정리한다.

## 목차
- [환경] Windows PyTorch 설치
0. 어제(torch04_1)에서 추가된 것
1. GPU 설정 — `DEVICE`와 `.to()`
2. 학습 — `model.train()`
3. 평가 — `model.eval()` + `torch.no_grad()`
4. 예측 — 새 값 넣기

---

## [환경] Windows PyTorch 설치

어제(11/30)는 **WSL(리눅스 우분투)** 에 설치했고, 오늘은 **윈도우에 직접** PyTorch를 설치하는 방법이다.

```bash
conda create -n torch215w python=3.11    # 윈도우용 conda 환경 (이름 끝 w = Windows, WSL의 torch215와 구분)
activate torch215w                        # 환경 활성화

# 윈도우 PyTorch 설치 — CUDA 빌드를 index-url로 지정
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu132
```

- **`conda create -n torch215w python=3.11`**: 윈도우용 가상환경을 만든다. 이름 끝의 `w`로 어제 만든 WSL 환경(`torch215`)과 구분한다.
- **`activate torch215w`**: 윈도우(Anaconda Prompt)에서는 `conda activate` 대신 `activate`만으로도 환경을 켤 수 있다.
- **`--index-url https://download.pytorch.org/whl/cu132`**(핵심): PyTorch를 **어느 CUDA 빌드로 받을지** 지정하는 공식 설치 주소다. `cu132`는 CUDA 13.2용 빌드를 뜻한다(실습 환경 기준 표기). WSL에선 `pip3 install torch torchvision`만으로 받았지만, **윈도우에선 `--index-url`로 CUDA 버전을 명시해 GPU 빌드를 받는다.** GPU 없이 CPU만 쓸 때는 `.../whl/cpu` 주소를 쓴다.

---

## 0. 어제(torch04_1)에서 추가된 것

데이터 준비(`FloatTensor`+`unsqueeze`)·모델(`nn.Linear(1,1)`)·학습 5단계(`zero_grad→forward→loss→backward→step`)는 어제와 같다. 오늘 새로 붙은 것은 세 가지다.

1. **GPU 사용**: 장치를 정하고(`DEVICE`) 모델을 그 장치로 올린다(`.to(DEVICE)`).
2. **학습/평가 모드 구분**: `model.train()`(학습) ↔ `model.eval()`(평가).
3. **평가·예측 함수**: `torch.no_grad()`로 기울기 계산을 끄고 손실을 재고, 새 입력의 예측값을 뽑는다.

---

## 1. GPU 설정 — `DEVICE`와 `.to()`

```python
USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')   # GPU 있으면 cuda, 없으면 cpu
print('torch:', torch.__version__, '사용 DEVICE:', DEVICE)

model = nn.Linear(1, 1).to(DEVICE)    # ★ 모델을 지정한 장치로 이동
```

- **`torch.device('cuda'/'cpu')`**: 연산을 수행할 장치 객체. `torch.cuda.is_available()`로 GPU 유무를 보고 자동 선택한다.
- **`.to(DEVICE)`**: 모델(또는 텐서)을 **그 장치로 옮긴다.** GPU에서 학습하려면 모델을 `.to(DEVICE)`로 올려야 한다.
- (보충) 이 코드는 **모델만** `.to(DEVICE)` 하고 입력 `x`·`y`는 옮기지 않았다. CPU 환경(`cuda` 없음)에서는 모두 CPU라 문제없지만, **GPU 환경이라면 모델(cuda)과 데이터(cpu)의 장치가 달라 오류**가 난다. 정석은 데이터도 `x = x.to(DEVICE)`로 같은 장치에 맞추는 것이다(어제 쓴 `set_default_device`도 같은 목적).

---

## 2. 학습 — `model.train()`

```python
def train(model, criterion, optimizer, x, y):
    model.train()              # ★ 학습 모드로 전환
    optimizer.zero_grad()      # 기울기 초기화
    hypothesis = model(x)      # 순전파
    loss = criterion(hypothesis, y)   # 손실(MSE)
    loss.backward()            # 역전파(기울기 계산)
    optimizer.step()           # 가중치 갱신
    return loss.item()
```

- **`model.train()`**: 모델을 **학습 모드**로 둔다. **Dropout·BatchNormalization** 같은 층은 학습할 때와 평가할 때 동작이 달라서(예: 학습 땐 Dropout이 일부 뉴런을 끄고, 평가 땐 모두 사용), 모드를 명시해야 한다. 이 단순 선형모델엔 그런 층이 없지만, **습관적으로 학습 함수 시작에 `train()`을 둔다.**
- 나머지 5단계는 어제와 동일하다.

---

## 3. 평가 — `model.eval()` + `torch.no_grad()`

Keras의 `model.evaluate(x, y)`에 해당하는 평가 함수를 직접 만든다.

```python
def evaluate(model, criterion, x, y):
    model.eval()                   # ★ 평가 모드로 전환
    with torch.no_grad():          # ★ 기울기 계산 끄기
        y_predict = model(x)
        loss2 = criterion(y, y_predict)
    return loss2.item()

last_loss = evaluate(model, criterion, x, y)
print("최종 loss : ", last_loss)   # 예: 0.0494...
```

- **`model.eval()`**: 모델을 **평가 모드**로 전환(학습 모드의 반대). Dropout·BatchNorm이 평가에 맞게 동작하도록 한다.
- **`with torch.no_grad():`**: 이 블록 안에서는 **기울기(gradient)를 계산·저장하지 않는다.** 평가·추론은 학습(가중치 갱신)을 하지 않으므로 기울기가 불필요하고, 끄면 **메모리와 속도가 절약**된다. 평가·예측에는 거의 항상 붙인다.
- (보충) `criterion(y, y_predict)`는 인자 순서가 (정답, 예측)으로, 보통 쓰는 (예측, 정답)과 반대다. **MSE는 두 값의 차를 제곱**해 순서가 바뀌어도 결과값은 같지만, 관례상 `criterion(예측, 정답)` 순으로 쓰는 게 일관적이다.

---

## 4. 예측 — 새 값 넣기

Keras의 `model.predict`처럼, 학습한 모델에 **새 입력**을 넣어 결과를 얻는다.

```python
result = model(torch.Tensor([[4]]))       # x=4일 때 예측 (실습 코드. 권장하는 형태는 아래)
print("4의 예측값 : ", result)             # tensor([[3.5542]], grad_fn=<AddmmBackward0>)
print("4의 예측값 : ", result.item())      # 3.5542...  ← 숫자만
```

- 입력도 모델과 **같은 형태(2차원 `[[4]]`)** 로 넣는다(학습 때 `[3,1]`이었던 것과 동일한 구조).
- 출력은 **텐서**라 `tensor([[3.5542]], grad_fn=...)` 형태로 나오고, **`.item()`** 으로 **파이썬 숫자 하나**만 꺼낸다. `grad_fn=<AddmmBackward0>`은 이 텐서가 어떤 연산(선형층의 행렬곱+덧셈)으로 계산됐는지 기록된 흔적으로, 자동 미분을 위한 것이다.
- x=1,2,3 → y=1,2,3을 학습했으니 이상적으론 x=4의 답이 4지만, 100 에폭·SGD로는 아직 3.55 정도다(학습이 더 필요하거나 학습률·에폭을 올리면 4에 가까워진다).
- (보충) 예측 입력(`torch.Tensor([[4]])`)도 모델과 같은 장치에 둬야 한다. GPU 환경이면 `.to(DEVICE)`가 필요하고, 예측도 `torch.no_grad()` 안에서 하는 게 좋다. 답은 같지만 기울기 기록을 만들지 않는다. 권장하는 형태:
  ```python
  model.eval()
  with torch.no_grad():
      result = model(torch.tensor([[4.]]).to(DEVICE))
  ```

---

## 한 줄 요약

> 어제의 PyTorch 선형회귀에 **GPU·평가·예측**을 더했다. **GPU**는 `DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')`로 장치를 정하고 **`.to(DEVICE)`** 로 모델(과 데이터)을 올린다 — 모델과 데이터는 같은 장치에 있어야 한다. 학습 함수엔 **`model.train()`**, 평가 함수엔 **`model.eval()`** 로 모드를 전환하는데, 이는 Dropout·BatchNorm이 학습/평가 때 다르게 동작하기 때문이다. **평가·예측은 `with torch.no_grad():`** 안에서 수행해 기울기 계산을 꺼 메모리·속도를 아끼고(Keras `evaluate`에 대응), 새 값 예측은 `model(torch.tensor([[4.]]).to(DEVICE))`처럼 입력도 같은 장치에 두고 결과 텐서에서 **`.item()`** 으로 숫자를 꺼낸다(`grad_fn`은 자동미분용 연산 기록).
