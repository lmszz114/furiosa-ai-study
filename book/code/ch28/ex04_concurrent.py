import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from client import client, get_model

model = get_model()

def ask(prompt):
    start = time.perf_counter()
    usage = client.chat.completions.create(
        model=model, temperature=0, max_tokens=40,
        extra_body={'cache_prompt': False},
        messages=[{'role': 'user', 'content': prompt}],
    ).usage
    return time.perf_counter() - start, usage.completion_tokens

prompts = [f'NPU 추론 최적화 방법 {i}번을 설명해 줘.' for i in range(8)]
ask(prompts[0])                                    # 첫 실행은 재지 않는다

print('동시 요청  전체 시간  평균 지연    RPS    TPS')
for workers in [1, 2, 4, 8]:
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(ask, prompts))
    total = time.perf_counter() - start
    delay = statistics.mean(r[0] for r in results)
    tokens = sum(r[1] for r in results)
    print(f'{workers:>6}   {total:>8.2f}초 {delay:>8.2f}초 '
          f'{len(results) / total:>7.2f} {tokens / total:>6.1f}')
