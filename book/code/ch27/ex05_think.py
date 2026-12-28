import time
from client import client, get_model

def ask(max_tokens, thinking):
    start = time.perf_counter()
    first = {}
    count = {'reasoning_content': 0, 'content': 0}
    stream = client.chat.completions.create(
        model=get_model(), temperature=0, max_tokens=max_tokens, stream=True,
        extra_body={'chat_template_kwargs': {'enable_thinking': thinking}},
        messages=[{'role': 'user',
                   'content': '하늘은 왜 파란가? 한 문장으로 답해 줘.'}])
    for chunk in stream:
        for key in count:
            if chunk.choices and getattr(chunk.choices[0].delta, key, None):
                first.setdefault(key, time.perf_counter() - start)
                count[key] += 1
    print(f'생각 {thinking}, 상한 {max_tokens}')
    print('  생각 조각', count['reasoning_content'], ' 답 조각', count['content'],
          ' 답이 시작된 시각', round(first.get('content', -1), 2))

ask(100, True)
ask(1000, True)
ask(1000, False)
