# 부록 B. 자주 만나는 오류

오류는 실력이 모자라다는 신호가 아니라 컴퓨터가 알려 주는 단서다. 이 부록의 메시지는 부록 A.5절의 버전에서 일부러 오류를 내어 옮긴 것이다. 긴 것은 중요한 부분만 남겼다. 버전이 다르면 문장이 조금 다를 수 있다.

## B.1 오류 메시지 읽는 법

1. **맨 아랫줄부터 읽는다.** 오류의 종류와 이유가 거기에 있다. 텐서플로는 마지막 몇 줄 위에 있을 때도 있다.
2. **위로 올라가며 내 파일 이름을 찾는다.** 라이브러리 안쪽은 건너뛴다. 내가 쓴 줄 가운데 마지막에 나온 것이 문제가 드러난 곳이다.
3. **그 줄 바로 앞에서 `shape`와 `dtype`을 찍는다.** 이 책에서 만나는 오류의 상당수는 여기서 풀린다.

```python 가장 먼저 해 볼 일
print(x_train.shape, x_train.dtype)
print(y_train.shape, y_train.dtype)
```

검색할 때는 오류의 마지막 줄만 넣는다. 내 폴더 이름이나 변수 이름은 뺀다.

## B.2 모양이 맞지 않을 때

### 입력의 열 개수가 다르다

```text 오류 메시지
ValueError: Input 0 with name 'None' of layer 'dense' is incompatible with the layer:
expected axis -1 of input shape to have value 3,
but received input with shape (10, 2)
```

모델은 열이 3개라고 알고 있는데 2개를 넣었다. `input_dim`이나 `input_shape`를 데이터의 열 개수에 맞춘다(6.5절).

### x와 y의 개수가 다르다

```text 오류 메시지
ValueError: Data cardinality is ambiguous.
Make sure all arrays contain the same number of samples.
'x' sizes: 10
'y' sizes: 9
```

문제는 10개인데 정답은 9개다. 한쪽에서만 행을 지웠거나 `train_test_split`이 돌려준 네 값의 순서를 바꿔 받았을 때 자주 생긴다(2.2절). 사이킷런에서는 `inconsistent numbers of samples: [10, 9]`라고 나온다.

### LSTM을 쌓았더니 오류가 난다

```text 오류 메시지
ValueError: Input 0 with name 'None' of layer 'lstm_2' is incompatible with the layer:
expected ndim=3, found ndim=2. Full shape received: (None, 4)
```

LSTM은 3차원을 받는데 앞의 LSTM이 마지막 결과만 내보내 2차원이 되었다. 앞쪽 층에 `return_sequences=True`를 적는다(11장).

### 하나만 예측하려는데 안 된다

```text 오류 메시지
ValueError: Invalid input shape for input Tensor("data:0", shape=(3,), dtype=float32) ...
Expected shape (None, 3), but input has incompatible shape (3,)
```

데이터가 하나여도 행의 축이 있어야 한다. `np.array([1, 2, 3])`이 아니라 `np.array([[1, 2, 3]])`을 넣는다(1.7절). 파이썬 리스트를 바로 넣으면 `Unrecognized data type`이 나오므로 `np.array`로 감싼다.

## B.3 값과 라벨이 문제일 때

### 정답의 모양과 loss가 맞지 않는다

```text 오류 메시지
ValueError: Arguments `target` and `output` must have the same rank (ndim).
Received: target.shape=(10,), output.shape=(10, 3)
```

정답이 0, 1, 2 같은 숫자인데 `categorical_crossentropy`를 썼다. 정답을 원-핫으로 바꾸거나 loss를 `sparse_categorical_crossentropy`로 바꾼다(5.4절).

### 라벨이 출력 노드 수보다 크다

```text 오류 메시지
Received a label value of 3 which is outside the valid range of [0, 3).
```

출력 노드가 3개면 라벨은 0, 1, 2만 된다. 노드 수를 종류의 수와 맞춘다. 라벨이 1부터 시작한다면 1을 빼서 0부터 시작하게 한다.

### 단어 번호가 임베딩 표를 벗어난다

```text 오류 메시지
indices[0,2] = 30 is not in [0, 30)
```

표가 30줄이면 0번부터 29번까지만 있다. `input_dim`을 **가장 큰 번호 + 1**로 잡는다(12.3절).

### 글자가 섞여 있다

```text 오류 메시지
ValueError: Invalid dtype: object
```

숫자만 있어야 할 자리에 글자나 날짜가 남아 있다. `df.dtypes`로 `object`나 `str`인 열을 찾아 숫자로 바꾸거나 뺀다.

## B.4 pandas와 사이킷런

| 메시지 | 이유와 해결 |
|---|---|
| `FileNotFoundError: ... './train.csv'` | 경로는 파이썬을 **실행한 폴더**에서 시작한다. `import os; print(os.getcwd())`로 지금 폴더를 확인한다 |
| `KeyError: 'b'` | 그런 이름의 열이 없다. `print(df.columns)`로 철자와 빈칸을 본다 |
| `Expected 2D array, got 1D array instead` | x는 2차원이어야 한다. 열이 하나면 `x.reshape(-1, 1)`로 바꾼다 |
| `Input X contains NaN` | 빈 값이 있다. 지우거나 채운다(3.4절) |
| `This StandardScaler instance is not fitted yet` | `fit` 없이 `transform`부터 불렀다. 훈련 데이터로 `fit`한다(6.2절) |
| `Classification metrics can't handle a mix of binary and continuous targets` | 정답은 0과 1인데 예측은 0.8 같은 확률이다. `np.round`나 `argmax`로 바꾼 뒤 채점한다(5장) |

## B.5 PyTorch

| 메시지 | 이유와 해결 |
|---|---|
| `mat1 and mat2 shapes cannot be multiplied (10x2 and 3x1)` | 데이터의 열은 2개, `nn.Linear`의 입력은 3개다. 앞 숫자끼리가 아니라 **가운데 두 숫자**(2와 3)가 같아야 한다 |
| `mat1 and mat2 must have the same dtype, but got Double and Float` | 넘파이의 기본은 64비트다. `dtype=torch.float32`로 만든다(17.2절) |
| `expected target dtype to be Long or Byte, but got Float` | `CrossEntropyLoss`의 정답은 정수다. `torch.long`으로 바꾼다(18.3절) |
| `Target 3 is out of bounds` | 라벨이 출력 개수보다 크다. B.3절과 같은 문제다 |
| `Using a target size ... that is different to the input size` | `(4,)`와 `(4, 1)`처럼 모양이 다르다. `BCELoss`는 멈추지만 `MSELoss`는 **경고만 하고 틀린 값으로 훈련한다**(17.6절) |
| `Can't call numpy() on Tensor that requires grad` | `.detach().cpu().numpy()`로 바꾼다. 예측할 때는 `torch.no_grad()` 안에서 계산한다 |
| `Trying to backward through the graph a second time` | 한 번 계산한 loss로 `backward`를 두 번 불렀다. 배치마다 예측부터 다시 한다(17.5절) |
| `Error(s) in loading state_dict ... size mismatch` | 저장할 때와 모델의 구조가 다르다. 같은 구조로 만든 뒤 불러온다(19.4절) |
| `cannot assign module before Module.__init__() call` | `__init__`의 첫 줄에 `super().__init__()`이 빠졌다(18.5절) |
| `Found no NVIDIA driver on your system` | GPU가 없는데 `cuda`로 보냈다. `torch.cuda.is_available()`로 장치를 고른다 |

## B.6 언어 모델

| 메시지 | 이유와 해결 |
|---|---|
| `Connection error` | 서버가 꺼져 있거나 주소가 틀렸다. Ollama가 켜져 있는지, 주소 끝에 `/v1`이 있는지 본다 |
| `Missing credentials. Please pass an api_key` | 키를 읽지 못했다. `.env` 파일의 자리와 `load_dotenv()`를 확인한다. 내 컴퓨터의 모델이면 `base_url`과 아무 키나 적는다 |
| `Input to ChatPromptTemplate is missing variables` | 프롬프트의 `{이름}`과 넘긴 이름이 다르다. JSON처럼 중괄호를 글자로 쓰려면 `{{`와 `}}`로 두 번 적는다 |
| `No module named 'langchain.chains'` | 옛 버전의 예제다. 1.x에서는 자리가 바뀌었다. 21장의 방식으로 쓴다 |
| `No module named 'langchain.text_splitter'` | `langchain_text_splitters`에서 가져온다(21.3절) |
| `GraphRecursionError` | 그래프가 끝나지 않고 돌았다. 한도를 늘리기 전에 끝나는 조건부터 본다(24.5절) |

`ModuleNotFoundError`가 나왔는데 분명히 설치했다면 **가상환경이 다른 것**이다. 프롬프트 앞의 이름을 확인하고 편집기에서도 같은 환경을 고른다.

## B.7 오류는 없는데 이상할 때

가장 찾기 어려운 문제는 오류가 나지 않는 문제다. 증상으로 찾는다.

| 증상 | 먼저 의심할 것 |
|---|---|
| loss가 `nan`이다 | 빈 값이 섞였다(3.4절). 없다면 학습률이 크다(7.4절) |
| loss가 거의 줄지 않는다 | 스케일링을 하지 않았다(6.1절). 학습률이 너무 작거나 크다(7.4절) |
| 훈련 점수만 좋다 | 과적합이다. 검증 데이터로 멈출 때를 찾는다(4.2절) |
| 점수가 너무 좋다 | 정답이 새어 들어갔다(6.2절, 11.4절) |
| 정확도는 높은데 쓸모가 없다 | 한쪽 종류가 훨씬 많다. 혼동 행렬을 본다(5.3절) |
| 분류 모델이 한 종류만 고른다 | 라벨과 loss가 맞는지, 마지막 활성화 함수가 맞는지 본다(5.4절) |
| 새 사진만 엉뚱하게 맞힌다 | 훈련할 때와 전처리가 다르다(10.4절) |
| PyTorch 점수가 실행마다 흔들린다 | 예측 전에 `model.eval()`을 부르지 않았다(19.2절) |
| 언어 모델의 답이 중간에 끊긴다 | `finish_reason`이 `length`인지 본다(25.4절) |
| 언어 모델이 없는 말을 한다 | 찾아온 문서에 답이 있는지부터 본다(21.6절) |

그래도 모르겠다면 **문제를 작게 만든다.** 데이터를 10줄로 줄이고 층을 하나만 남긴다. 작은 데이터를 외우지도 못한다면 데이터나 loss가 잘못된 것이고, 잘 외운다면 방금 뺀 것 가운데 범인이 있다.
