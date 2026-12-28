import time
from client import client, get_model

model = get_model()
rule = 'NPU 추론 최적화에 대한 설명이다. 질문에 짧게 답한다. ' * 40
questions = ['KV 캐시란?', '배칭이란?', '양자화란?', '프리필이란?']

def ask(prompt):
    start = time.perf_counter()
    usage = client.chat.completions.create(
        model=model, temperature=0, max_tokens=1,  # 첫 토큰까지만 잰다
        messages=[{'role': 'user', 'content': prompt}]).usage
    cached = usage.prompt_tokens_details.cached_tokens
    return time.perf_counter() - start, usage.prompt_tokens, cached

for title, make in [('질문을 앞에 두면', lambda q: q + '\n' + rule),
                    ('질문을 뒤에 두면', lambda q: rule + '\n' + q)]:
    print(title)
    for q in questions:
        seconds, tokens, cached = ask(make(q))
        print(f'  입력 {tokens}  재사용 {cached:>4} ({cached / tokens:4.0%})'
              f'  {seconds:.2f}초  {q}')
