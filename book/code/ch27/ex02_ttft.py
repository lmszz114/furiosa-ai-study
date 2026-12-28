import time
from client import client, get_model

model = get_model()
start = time.perf_counter()                        # 요청을 보내기 전에 잰다
stream = client.chat.completions.create(
    model=model, temperature=0, max_tokens=40, stream=True,
    messages=[{'role': 'user', 'content': 'NPU의 장점을 한 문장으로 말해 줘.'}],
)
for i, chunk in enumerate(stream):
    now = time.perf_counter() - start
    if i < 4 and chunk.choices:
        delta = chunk.choices[0].delta
        print(f'{i + 1}번째 조각 {now:.3f}초  role={delta.role}'
              f'  content={delta.content!r}')
print(f'끝 {now:.3f}초')
