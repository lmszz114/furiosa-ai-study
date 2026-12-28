# 부록 A. GPU 환경 설정하기

이 책의 예제는 GPU 없이 실행했다. 그래서 이 부록은 꼭 필요하지 않다. 내 컴퓨터에 NVIDIA GPU가 있고 큰 이미지나 긴 글을 훈련할 때 펴 보면 된다.

여기 적은 명령은 GPU가 있어야 확인할 수 있어서 책에서 직접 실행하지 못했다. 2026년 12월의 공식 설치 문서와 배포 파일을 보고 정리했다. 이 분야는 금방 바뀌므로 설치 전에 A.5절의 링크를 함께 확인하자.

## A.1 먼저 고르기

| 하려는 일 | 권하는 방법 |
|---|---|
| 1~3부를 따라 한다 | CPU로 충분하다 |
| 윈도우에서 PyTorch에 GPU를 쓴다 | 윈도우에 바로 설치한다(A.2절) |
| 윈도우에서 텐서플로에 GPU를 쓴다 | WSL2 안에 설치한다(A.3절) |
| 리눅스에서 GPU를 쓴다 | 두 라이브러리 모두 바로 설치한다 |
| 맥을 쓴다 | 텐서플로는 공식 GPU 지원이 없다. PyTorch는 `mps` 장치를 쓴다 |

GPU를 쓰려면 먼저 드라이버가 있어야 한다. 터미널에서 확인한다.

```bash 터미널
nvidia-smi
```

GPU 이름과 메모리가 표로 나오면 드라이버는 준비된 것이다. 명령을 찾을 수 없다고 나오면 NVIDIA 홈페이지에서 드라이버를 설치한다. 표 위쪽의 `CUDA Version`은 **이 드라이버가 지원하는 가장 높은 버전**이다. CUDA가 설치되어 있다는 뜻이 아니다.

## A.2 PyTorch

https://pytorch.org/get-started/locally/ 에서 운영체제와 CUDA 버전을 고르면 명령을 만들어 준다. 모양은 다음과 같다. `<버전>` 자리는 화면에 나온 값을 그대로 쓴다.

```bash 터미널
conda create -n torch python=3.11 -y
conda activate torch
pip install torch --index-url https://download.pytorch.org/whl/cu<버전>
```

**윈도우에서 `pip install torch`만 실행하면 CPU용이 설치된다.** 오류가 나지 않아서 GPU를 안 쓰고 있다는 것을 모르고 지나치기 쉽다. 필요한 CUDA 파일은 함께 들어오므로 CUDA 툴킷을 따로 설치하지 않아도 된다.

```python 확인하기
import torch
print(torch.__version__)                  # +cpu로 끝나면 CPU용이다
print(torch.cuda.is_available())          # True가 나와야 한다
```

이미 CPU용을 설치했다면 `pip uninstall torch`로 지우고 다시 설치한다.

## A.3 텐서플로

**텐서플로 2.10은 윈도우에서 바로 GPU를 쓸 수 있는 마지막 버전이다.** 2.11부터는 윈도우에 설치하면 GPU가 있어도 CPU로 계산한다. 최신 버전에서 GPU를 쓰려면 윈도우 안에서 리눅스를 실행하는 **WSL2**가 필요하다.

관리자 권한으로 PowerShell을 열어 WSL2를 설치하고 컴퓨터를 다시 켠다.

```bash PowerShell(관리자)
wsl --install
```

그다음 시작 메뉴에서 Ubuntu를 열어 설치한다. 드라이버는 **윈도우에만** 설치한다. 우분투 안에 리눅스용 드라이버를 또 설치하면 오히려 망가진다.

```bash Ubuntu(WSL2)
nvidia-smi
sudo apt install -y python3-venv
python3 -m venv ~/tf
source ~/tf/bin/activate
pip install 'tensorflow[and-cuda]'
```

`[and-cuda]`를 붙이면 맞는 버전의 CUDA와 cuDNN이 함께 설치된다. 버전을 하나씩 맞출 필요가 없다.

```python 확인하기
import tensorflow as tf
print(tf.config.list_physical_devices('GPU'))     # 빈 목록 []이면 CPU로 돈다
```

<div class="box">

**수업에서 쓴 옛 방식**

수업에서는 WSL2 없이 윈도우에 바로 설치했다. 파이썬 3.10, `tensorflow-gpu` 2.9.3, CUDA 11.2, cuDNN 8.1을 정확히 맞추는 방식이다. 하나라도 어긋나면 GPU를 찾지 못한다. 이 책의 코드는 케라스 3을 기준으로 하므로 2.9에서는 그대로 실행되지 않는 예제가 있을 수 있다. 옛 코드를 실행해야 할 때만 쓰기를 권한다.

</div>

## A.4 GPU를 쓸 때 자주 겪는 일

**메모리가 부족하다.** `out of memory`나 `ResourceExhaustedError`가 나오면 `batch_size`를 절반으로 줄인다. 그래도 안 되면 이미지 크기나 시퀀스 길이를 줄인다. 다른 노트북이나 터미널이 GPU를 붙잡고 있는지도 `nvidia-smi`로 확인한다.

**텐서플로가 메모리를 모두 차지한다.** 텐서플로는 처음에 GPU 메모리를 거의 다 잡아 둔다. 다른 프로그램과 함께 쓰려면 필요한 만큼만 쓰게 한다. 모델을 만들기 전에 적는다.

```python 필요한 만큼만 쓰기
for gpu in tf.config.list_physical_devices('GPU'):
    tf.config.experimental.set_memory_growth(gpu, True)
```

**GPU인데 더 느리다.** 고장이 아니다. 모델과 데이터가 작으면 GPU로 옮기는 시간이 계산하는 시간보다 길다. 1부의 작은 예제는 CPU가 더 빠를 때가 많다.

**결과가 조금 다르다.** GPU는 여러 계산을 동시에 하면서 더하는 순서가 달라진다. 시드를 고정해도 소수점 아래가 달라질 수 있다. 19.5절에서 다룬 내용이다.

## A.5 이 책을 실행한 버전

오류가 났는데 책의 코드와 같다면 버전부터 비교한다. `pip list`로 볼 수 있다.

| 부 | 라이브러리와 버전 |
|---|---|
| 1~3부 | 텐서플로 2.22.1, 케라스 3.16.0, 사이킷런 1.10.0, pandas 3.1.2, 넘파이 2.5.5, XGBoost 3.5.0, LightGBM 4.7.0, CatBoost 1.2.10 |
| 4부 | PyTorch 2.16.0, 사이킷런 1.10.0 |
| 5부 | LangChain 1.7.1, langchain-openai 1.8.11, langchain-chroma 1.2.0, LangGraph 1.3.6, Chroma 1.5.9, Gradio 6.34.0 |
| 6부 | openai 3.76.1, furiosa-llm 2026.4.1(문서 기준) |

1~4부는 파이썬 3.13에서, 5부와 6부는 3.11에서 실행했다. 같은 버전으로 맞추려면 `pip install tensorflow==2.22.1`처럼 뒤에 버전을 적는다.

설치 방법이 바뀌었는지는 다음에서 확인한다.

- 텐서플로 : https://www.tensorflow.org/install/pip
- PyTorch : https://pytorch.org/get-started/locally/
- WSL2에서 CUDA 쓰기 : https://docs.nvidia.com/cuda/wsl-user-guide/index.html
- FuriosaAI : https://developer.furiosa.ai
