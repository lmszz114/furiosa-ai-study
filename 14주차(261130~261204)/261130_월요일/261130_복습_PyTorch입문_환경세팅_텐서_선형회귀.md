# 261130 복습 — PyTorch 입문: 환경 세팅 · 텐서 · 선형회귀

> 오늘부터 딥러닝 프레임워크를 **TensorFlow/Keras에서 PyTorch로** 바꾼다. 앞부분은 **환경 세팅**(WSL + Miniconda + PyTorch + GPU/CUDA), 뒷부분은 **PyTorch 기초**(텐서·device·`nn.Linear`)와 **선형회귀 학습 루프**다. 특히 같은 선형회귀를 Keras와 PyTorch로 비교하며, "Keras의 `fit` 한 줄이 PyTorch에선 어떤 단계들로 풀어지는지"를 익힌다.

## 목차
0. 환경 세팅 — WSL · Miniconda · PyTorch
1. torch01_gpu — GPU/CUDA 확인
2. torch02_device — 텐서와 device
3. torch03 — `nn.Linear`과 기본 장치
4. torch04_1 — 선형회귀 학습 루프
5. Keras vs PyTorch 대응

---

## 0. 환경 세팅 — WSL · Miniconda · PyTorch

PyTorch(특히 GPU 버전)는 리눅스 환경에서 다루기 편해, 윈도우 안에 리눅스를 까는 **WSL**로 전용 환경을 만든다. (NPU 실습과는 별개의 로컬 GPU용 토치 환경)

### (1) WSL 우분투 설치 — 윈도우 CMD에서
```bash
wsl --install Ubuntu-24.04 --name torch2611   # 우분투 24.04를 torch2611이라는 이름으로 설치
# 설치 중 유저네임: torch01 로 설정
cd ~                 # 홈(루트) 디렉토리로 이동
nvidia-smi           # GPU·드라이버 인식 확인 (NVIDIA 상태 표)
```
```bash
sudo apt update          # 패키지 목록 최신화
sudo apt upgrade -y      # 설치된 패키지 업그레이드
sudo apt install -y wget curl git build-essential   # 빌드 도구·다운로드 도구 설치
```
- **`wsl --install`**: 윈도우에 리눅스(우분투)를 설치한다. `--name`으로 인스턴스 이름을 지정해 여러 환경을 분리한다.
- **`nvidia-smi`**: GPU가 제대로 잡히는지 확인하는 명령(GPU 이름·드라이버·메모리 표시).
- **`build-essential`**: 컴파일러(gcc 등) 묶음. 많은 파이썬 패키지가 설치 시 컴파일을 필요로 해 미리 깐다.

### (2) Miniconda 설치
```bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh  # 설치 스크립트 다운로드
bash ~/Miniconda3-latest-Linux-x86_64.sh    # 스크립트 실행해 설치
source ~/.bashrc                            # 설정 반영 (conda 명령 활성화)
python                                      # 파이썬 실행해 1+1 등으로 동작 확인 후 종료
```
- **Miniconda**: 가상환경·패키지 관리 도구(아나콘다의 경량판). `source ~/.bashrc`로 설치 후 터미널에 conda를 인식시킨다.

### (3) 가상환경 생성 + PyTorch 설치
```bash
conda create -n torch215 python==3.11 -y    # torch215 환경을 파이썬 3.11로 생성
# (약관 오류 시: conda tos accept 후 다시 create)
conda activate torch215                     # 환경 활성화
mkdir study-torch                           # 작업 폴더 생성

pip3 install torch torchvision              # PyTorch 설치
```
```python
>>> import torch
>>> torch.__version__
'2.15.0+cu132'      # (실습 환경 출력) 버전 + CUDA 빌드 표기
```
- **`conda create -n 이름 python==버전`**: 격리된 가상환경을 만든다. 프로젝트마다 라이브러리 버전 충돌을 피하려는 것.
- **`torch` + `torchvision`**: PyTorch 본체와, 이미지 관련 유틸(데이터셋·변환) 패키지.
- 버전 표기 **`+cu132`** 는 해당 CUDA 빌드로 설치됐다는 뜻(GPU 연산 지원). 숫자는 설치 시점·환경에 따라 다르다.

### (4) CUDA 툴킷 충돌 정리
```bash
# 설치 과정에서 nvidia-cuda-toolkit이 기존 것과 충돌해 제거
sudo apt purge nvidia-cuda-toolkit
sudo apt autoremove --purge
sudo apt clean
```
- (보충) `sudo apt install nvidia-cuda-toolkit`을 따로 했다가 기존 설치와 **충돌**이 나, 위 명령들로 제거·정리했다. PyTorch는 설치 시 자체 CUDA 런타임을 함께 가져오므로, 보통 별도의 시스템 CUDA 툴킷 없이도 GPU 연산이 된다.

---

## 1. torch01_gpu — GPU/CUDA 확인

PyTorch가 GPU를 쓸 수 있는 상태인지 점검하는 스크립트다.

```python
import torch

print("torch 버전: ", torch.__version__)
print("CUDA 사용 가능 여부: ", torch.cuda.is_available())   # True면 GPU 사용 가능
print("사용 가능 GPU 갯수: ", torch.cuda.device_count())

if torch.cuda.is_available():
    device = torch.cuda.current_device()
    print("현재 GPU 이름: ", torch.cuda.get_device_name(device))
    print("GPU 메모리: ", torch.cuda.get_device_properties(0).total_memory / 1024**3, "GB")

print("CUDA 버전: ", torch.version.cuda)
print("cuDNN 버전: ", torch.backends.cudnn.version())
```

- **`torch.cuda.is_available()`**: GPU(CUDA) 사용 가능 여부. PyTorch로 GPU 학습을 하려면 이게 `True`여야 한다.
- **`device_count()`·`get_device_name()`·`get_device_properties()`**: GPU 개수·이름·메모리를 확인한다. `total_memory / 1024**3`은 바이트를 GB로 환산한 것.
- **CUDA / cuDNN**: CUDA는 NVIDIA GPU 연산 플랫폼, cuDNN은 그 위의 딥러닝 가속 라이브러리. 버전 확인으로 GPU 환경이 제대로 깔렸는지 점검한다.

---

## 2. torch02_device — 텐서와 device

**텐서(Tensor)는 PyTorch의 기본 자료구조**로, numpy 배열과 비슷하지만 **GPU 연산과 자동 미분**을 지원한다.

```python
import torch

a = torch.tensor([1., 2., 3.])
b = torch.tensor([4., 5., 6.])
c = a + b                # 텐서끼리 연산 (원소별 덧셈)
print(c)                 # tensor([5., 7., 9.])
print(c.device)          # cpu  ← 이 텐서가 올라가 있는 장치
```

- **`torch.tensor([...])`**: 리스트로 텐서를 만든다. 값에 `.`을 붙여(`1.`) 실수(float) 텐서로 만든다.
- **`.device`**: 그 텐서가 **CPU에 있는지 GPU(cuda)에 있는지**를 알려준다. PyTorch에서 핵심 개념 — **연산하려는 텐서들과 모델이 같은 장치에 있어야** 한다(한쪽은 CPU, 한쪽은 GPU면 오류). 기본은 CPU다.

---

## 3. torch03 — `nn.Linear`과 기본 장치

**`nn.Linear`는 완전연결층**(Keras의 `Dense`)이다. `set_default_device`로 앞으로 만들 텐서·모델의 기본 장치를 지정한다.

```python
import torch
import torch.nn as nn

device = 'cuda' if torch.cuda.is_available() else 'cpu'   # GPU 있으면 cuda, 없으면 cpu
torch.set_default_device(device)                          # 기본 장치 설정

x = torch.tensor([[1.], [2.], [3.]])
y = torch.tensor([[2.], [4.], [6.]])

model = nn.Linear(1, 1)      # 입력 1개 → 출력 1개 (y = wx + b)
hypothesis = model(x)        # 모델에 x를 넣어 예측값 계산(순전파)

print(x.device, hypothesis.device)   # 모두 지정한 device에 올라가 있음
```

- **`device = 'cuda' if ... else 'cpu'`**: GPU가 있으면 `cuda`, 없으면 `cpu`를 고르는 관용구. **`set_default_device(device)`** 로 이후 생성되는 텐서·모델을 그 장치에 올린다(CPU/GPU 혼용 오류 방지).
- **`nn.Linear(1, 1)`**: 입력 차원 1, 출력 차원 1인 선형층. 내부에 가중치 `w`와 편향 `b`를 갖고 `y = wx + b`를 계산한다. Keras의 `Dense(1, input_dim=1)`에 해당.
- **`model(x)`**: 모델에 입력을 넣어 예측값(hypothesis)을 얻는 **순전파(forward)**. 아직 학습 전이라 예측값은 초기 랜덤 가중치 기준이다.

---

## 4. torch04_1 — 선형회귀 학습 루프

PyTorch로 선형회귀를 **처음부터 끝까지** 학습시킨다. Keras의 `compile`·`fit`이 PyTorch에선 **직접 작성하는 단계들**로 풀어진다(코드 주석에 Keras 대응이 달려 있다).

```python
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

#1. 데이터
x = np.array([1,2,3]); y = np.array([1,2,3])
x = torch.FloatTensor(x).unsqueeze(1)   # [3] → [3, 1]
y = torch.FloatTensor(y).unsqueeze(1)
print(x.shape)   # torch.Size([3, 1])

#2. 모델
model = nn.Linear(1, 1)                 # = Dense(1, input_dim=1)

#3. 손실·옵티마이저  (= model.compile)
criterion = nn.MSELoss()                # 손실함수 = mse
optimizer = optim.SGD(model.parameters(), lr=0.01)   # 경사하강법

#4. 학습 루프  (= model.fit)
def train(model, criterion, optimizer, x, y):
    optimizer.zero_grad()           # ① 이전 기울기 초기화
    hypothesis = model(x)           # ② 순전파 (예측)
    loss = criterion(hypothesis, y) # ③ 손실 계산  (시그마(y-예측)^2 / n)
    loss.backward()                 # ④ 역전파 (기울기 계산)
    optimizer.step()                # ⑤ 가중치 갱신
    return loss.item()

epochs = 100
for epoch in range(1, epochs+1):
    loss = train(model, criterion, optimizer, x, y)
    print("epoch: {}, loss: {}".format(epoch, loss))
```

- **`torch.FloatTensor(x)`**: numpy 배열을 float32 텐서로 변환. **`.unsqueeze(1)`** 은 차원을 하나 추가해 `[3]`을 `[3, 1]`로 만든다 — `nn.Linear`는 입력을 **(샘플 수, 특성 수)** 형태의 2차원으로 받기 때문이다. (주석대로 요즘은 `torch.tensor(x, dtype=torch.float32)`도 많이 쓴다.)
- **학습 루프 5단계(가장 중요)** — Keras는 `fit` 한 줄이지만 PyTorch는 직접 쓴다:
  - **① `optimizer.zero_grad()`**: 기울기를 0으로 초기화. PyTorch는 기울기가 **누적**되므로, 매 반복마다 지우지 않으면 이전 기울기가 더해져 학습이 망가진다. (빼먹기 쉬운 필수 단계)
  - **② `model(x)`**: 순전파 — 현재 가중치로 예측.
  - **③ `criterion(hypothesis, y)`**: 손실 계산(MSE = 평균 제곱 오차).
  - **④ `loss.backward()`**: 역전파 — 손실을 각 가중치로 미분해 **기울기(gradient)를 계산**(갱신은 아직 안 함).
  - **⑤ `optimizer.step()`**: 계산된 기울기로 **가중치를 실제로 갱신**(경사하강법 한 걸음).
- **`optim.SGD`**: 확률적 경사하강법(기본 경사하강). `Adam`으로 바꿔 쓸 수도 있다(`optim.Adam(...)`). **`loss.item()`** 은 텐서인 손실에서 숫자 값만 꺼낸다.
- (보충) 원본은 루프 변수도 `epochs`로 써서 바깥 `epochs`(100)를 덮어쓴다. `range(1, epochs+1)`이 먼저 평가돼 동작엔 문제없지만, 혼동을 피하려면 루프 변수는 `epoch`처럼 다르게 두는 게 좋다.

---

## 5. Keras vs PyTorch 대응

같은 선형회귀를 두 프레임워크로 비교하면 구조가 한눈에 들어온다.

| 단계 | Keras | PyTorch |
|---|---|---|
| 층 정의 | `Dense(1, input_dim=1)` | `nn.Linear(1, 1)` |
| 손실·옵티마이저 | `model.compile(loss='mse', optimizer='adam')` | `criterion = nn.MSELoss()` / `optimizer = optim.SGD(...)` |
| 학습 | `model.fit(x, y, epochs=100)` | 직접 루프: `zero_grad → forward → loss → backward → step` |
| 장치 | 자동 | `device` 지정·`set_default_device` (CPU/GPU 직접 관리) |

- **핵심 차이**: Keras는 `fit` 한 줄로 학습이 자동이지만, **PyTorch는 학습 루프를 직접 쓴다.** 번거롭지만 **학습 과정(순전파→손실→역전파→갱신)을 단계별로 제어**할 수 있어 연구·커스터마이징에 유리하다. 또 PyTorch는 **텐서·모델의 장치(CPU/GPU)를 직접 관리**해야 한다.

---

## 한 줄 요약

> 오늘부터 **PyTorch**로 전환했다. **환경 세팅**은 WSL(우분투)에 Miniconda로 가상환경(`conda create`)을 만들고 `pip3 install torch torchvision`으로 설치하며, `nvidia-smi`·`torch.cuda.is_available()`로 GPU/CUDA를 확인한다. **텐서**는 numpy 배열 같지만 GPU·자동미분을 지원하고, 연산하려면 텐서와 모델이 **같은 `device`(cpu/cuda)** 에 있어야 한다(`set_default_device`). **`nn.Linear(1,1)`** 은 Keras `Dense`에 해당하는 선형층이고, 입력은 `unsqueeze(1)`로 `[3]→[3,1]` 2차원으로 맞춘다. **선형회귀 학습 루프**는 Keras의 `compile`·`fit`을 직접 풀어 쓴 것으로, **`optimizer.zero_grad()`(기울기 초기화) → `model(x)`(순전파) → `criterion`(손실) → `loss.backward()`(역전파·기울기 계산) → `optimizer.step()`(가중치 갱신)** 5단계를 매 epoch 반복한다. Keras가 자동·간결하다면 PyTorch는 학습 과정을 단계별로 직접 제어하는 점이 가장 큰 차이다.
