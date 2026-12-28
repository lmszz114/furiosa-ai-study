# 261209 복습 — 파이썬 클래스·상속 · PyTorch 모델 클래스(nn.Module)

> 앞부분(A)은 파이썬의 **클래스와 상속**(`class`·`__init__`·`super()`)이다. 뒷부분(B)은 그 상속을 이용해, 지금까지 `nn.Sequential`로 만들던 모델을 **`nn.Module`을 상속한 클래스**로 작성한다 — 실무 PyTorch 코드의 표준 방식이다. A에서 배운 상속·`super().__init__()`·메서드가 B에서 그대로 쓰인다.

## 목차
**A. 파이썬 클래스와 상속**
1. p05_01 — 클래스·생성자·상속·`super()`
2. p05_02 — 클래스 변수와 상속 접근
**B. nn.Module로 모델 작성 (torch14)**
3. `nn.Sequential` → `nn.Module` 클래스 전환
4. `__init__` / `forward` 구조
5. 데이터셋별 적용 (iris·wine·california·cancer)

---

# A. 파이썬 클래스와 상속

## 1. p05_01 — 클래스·생성자·상속·`super()`

**클래스는 데이터(속성)와 기능(메서드)을 묶는 설계도**다. `__init__`은 인스턴스를 만들 때 자동 실행되는 **생성자**다.

```python
class Father:
    def __init__(self, name):      # 생성자: 객체 만들 때 자동 실행
        self.name = name           # self = 그 인스턴스 자신
        print("Father __init__ 실행됨")
        print(self.name, "아빠")

aaa = Father("python")   # → "Father __init__ 실행됨" / "python 아빠"
```

- **`__init__(self, ...)`**: 객체 생성 시 자동 호출. **`self`** 는 "만들어지는 그 인스턴스 자신"으로, `self.name = name`은 인자를 그 인스턴스의 속성으로 저장한다.
- `aaa = Father("python")` 하면 생성자가 돌면서 안의 코드가 실행된다.

**상속** — 기존 클래스(부모)의 기능을 물려받아 새 클래스(자식)를 만든다.

```python
class Son(Father):                 # Father를 상속
    def __init__(self, name):
        print("Son __init__ 시작")
        super().__init__(name)     # ★ 부모(Father)의 __init__ 호출
        print("Son __init__ 종료")

bbb = Son("keras")
# Son __init__ 시작
# Father __init__ 실행됨   ← super()로 부모 생성자가 실행됨
# keras 아빠
# Son __init__ 종료
```

- **`class Son(Father)`**: Father를 상속해 그 속성·메서드를 물려받는다.
- **`super().__init__(name)`**: **부모의 생성자를 호출**한다. 자식에서 `__init__`을 새로 정의하면 부모 것이 자동 실행되지 않으므로, `super()`로 직접 불러줘야 부모의 초기화(`self.name` 설정 등)가 된다. 실행 순서를 보면 "Son 시작 → (super로) Father 실행 → Son 종료"로, 부모 생성자가 중간에 끼어든다.
- 이 **`super().__init__()`** 이 B의 `nn.Module` 모델에서 똑같이 쓰인다.

## 2. p05_02 — 클래스 변수와 상속 접근

```python
class Father:
    def __init__(self, name): ...
    babo = 4          # 클래스 변수

class Son(Father):
    def __init__(self, name): ...
    genius = 5        # 클래스 변수

# 상속받은 변수 + 자기 변수 함께 사용
print(super().babo + self.genius)   # 4 + 5 = 9 (부모 변수 + 자기 변수)
print(self.babo + self.genius)      # 4 + 5 = 9 (상속받아 self로도 접근 가능)
```

- **클래스 변수**: 메서드 밖에 정의한 변수(`babo`·`genius`). 모든 인스턴스가 공유한다.
- **상속 접근**: 자식(Son)은 부모(Father)의 `babo`를 **물려받아** `self.babo`로도 쓸 수 있다. `super().babo`(부모 것 명시)와 `self.babo`(상속받은 것)가 같은 값(4)을 가리킨다.
- 접근 확인: `bbb.genius`·`Son.genius`=5, `aaa.babo`·`Father.babo`·`bbb.babo`·`Son.babo`=4 — 자식 인스턴스로도 부모 클래스 변수에 접근된다(상속).

---

# B. nn.Module로 모델 작성 (torch14)

## 3. `nn.Sequential` → `nn.Module` 클래스 전환

지금까지는 모델을 `nn.Sequential(...)`로 **층을 순서대로 나열**해 만들었다. 오늘은 **`nn.Module`을 상속한 클래스**로 바꾼다. 둘은 같은 모델이지만, 클래스 방식은 **데이터 흐름(forward)을 직접 제어**할 수 있어 더 유연하다(분기·스킵 연결 등 복잡한 구조에 필수). 실무 PyTorch는 이 방식이 표준이다.

```python
# 이전 방식
# model = nn.Sequential(
#     nn.Linear(4, 64), nn.ReLU(),
#     nn.Linear(64, 32), nn.LeakyReLU(),
#     nn.Linear(32, 16), nn.Linear(16, 3),
# ).to(DEVICE)

# 클래스 방식
class Model(nn.Module):                    # ★ nn.Module 상속
    def __init__(self, input_dim, output_dim):
        super().__init__()                 # ★ 부모(nn.Module) 생성자 필수 호출
        self.linear1 = nn.Linear(input_dim, 64)   # 쓸 층들을 self로 등록
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(64, 32)
        self.leakyrelu = nn.LeakyReLU()
        self.linear3 = nn.Linear(32, 16)
        self.linear4 = nn.Linear(16, output_dim)   # 실습 코드는 3으로 적혀 있음(아래 보충)

    def forward(self, x):                   # ★ 순전파: 데이터가 층을 통과하는 흐름
        x = self.linear1(x)
        x = self.relu(x)
        x = self.linear2(x)
        x = self.leakyrelu(x)
        x = self.linear3(x)
        x = self.linear4(x)
        return x

model = Model(4, 3).to(DEVICE)
```
- (보충) 실습 코드는 마지막 층을 `nn.Linear(16, 3)`으로 **숫자를 직접** 적어 인자로 받은 `output_dim`이 쓰이지 않는다. iris는 3종이라 우연히 맞지만 `Model(4, 5)`로 불러도 출력은 3개다. `output_dim`을 써야 다른 문제에도 그대로 쓸 수 있다. cancer의 `nn.Linear(10, 1)`도 같다.

## 4. `__init__` / `forward` 구조

클래스 모델은 **두 메서드가 짝**이다.

- **`__init__`**: 모델이 **쓸 층들을 준비(등록)** 하는 곳. 첫 줄 **`super().__init__()`** 은 필수 — `nn.Module`(부모)의 초기화를 해줘야 PyTorch가 층·파라미터를 추적한다(A에서 배운 `super().__init__()`이 여기 그대로). 층은 `self.linear1 = ...`처럼 **`self`에 담아** 등록한다.
- **`forward(self, x)`**: **입력 x가 층들을 어떤 순서로 통과하는지**(순전파)를 정의한다. `x`를 층에 차례로 넣어 변환하고 결과를 `return`한다. `nn.Sequential`이 자동으로 하던 "순서대로 통과"를 여기선 손으로 쓰는 것 — 그래서 중간에 조건 분기나 건너뛰기도 넣을 수 있다.
- **`forward`는 필수**: 없으면 `NotImplementedError: Module [Model] is missing the required "forward" function` 오류가 난다.
- **호출**: `model(x)`라고 쓰면 PyTorch가 내부적으로 **`forward(x)`를 실행**한다(직접 `model.forward(x)`를 부르지 않는다). 그래서 학습 루프의 `hypothesis = model(x)`가 그대로 작동한다.

## 5. 데이터셋별 적용 (iris·wine·california·cancer)

같은 클래스 틀을 문제 종류만 바꿔 네 데이터셋에 적용했다. **구조는 똑같고, `forward`의 마지막·손실 함수만 문제에 맞게** 바뀐다(지난 이진/다중/회귀 구성 규칙과 동일).

| 파일 | 문제 | 입력·출력 | forward 마지막 | 손실 | 평가 |
|---|---|---|---|---|---|
| class00_iris | 다중분류(3) | `Model(4, 3)` | 활성화 없음 | `CrossEntropyLoss` | `argmax`→`accuracy_score` |
| class08_wine | 다중분류(3) | `Model(13, 3)` | 활성화 없음 | `CrossEntropyLoss` | `argmax`→`accuracy_score` |
| class01_california | 회귀 | `Model(8, 1)` | 활성화 없음 | `MSELoss` | `r2_score` |
| class06_cancer | 이진분류 | `Model(30, 1)` | **`Sigmoid`** | `BCELoss`(권장: Sigmoid 없이 `BCEWithLogitsLoss`) | `np.round`→`accuracy_score` |

- **다중분류**(iris·wine): 출력 = 클래스 수, forward 끝에 활성화 없음(softmax는 `CrossEntropyLoss` 내장), 라벨 `long`, 예측 `argmax`.
- **회귀**(california): 출력 1, 활성화 없음, `MSELoss`, `r2_score`.
- **이진분류**(cancer): forward 끝에 **`self.sigmoid`** 를 넣고 `BCELoss`, 예측은 `np.round`(0.5 반올림)로 0/1.
- 공통 학습 루프(`zero_grad→model(x)→criterion→backward→step`)·`train_test_split`·`StandardScaler`는 이전과 동일하다. (옵티마이저가 `SGD(lr=0.01)`라 100에폭에선 정확도가 다소 낮게 나온다 — iris 약 0.87, wine 약 0.80. Adam으로 바꾸거나 에폭을 늘리면 오른다.)

---

## 한 줄 요약

> **파이썬 클래스**는 `class`+`__init__`(생성자)+`self`로 데이터와 기능을 묶고, **상속**(`class 자식(부모)`)으로 부모 기능을 물려받되 자식 생성자에서 **`super().__init__()`** 으로 부모 초기화를 직접 호출한다(클래스 변수도 상속돼 `self`로 접근). 이 상속을 그대로 써서 PyTorch 모델을 **`nn.Module`을 상속한 클래스**로 작성하는데, **`__init__`**(첫 줄 `super().__init__()` 필수, 층들을 `self`에 등록)과 **`forward(self, x)`**(입력이 층을 통과하는 순전파 흐름, 없으면 오류) 두 메서드가 짝이다. `model(x)`를 부르면 내부적으로 `forward`가 실행된다. `nn.Sequential`보다 흐름을 직접 제어해 유연하며 실무 표준이다. 같은 틀을 iris·wine(다중, CrossEntropyLoss)·california(회귀, MSELoss)·cancer(이진, Sigmoid+BCELoss)에 forward 마지막과 손실만 바꿔 적용했다.
