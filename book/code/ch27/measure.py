import time
from client import client, get_model

MODEL = get_model()

def run_once(prompt, max_tokens=100, cache=False):
    start = time.perf_counter()
    first = None
    usage = None
    text = ''
    stream = client.chat.completions.create(
        model=MODEL, temperature=0, max_tokens=max_tokens, stream=True,
        stream_options={'include_usage': True},    # 마지막 조각에 토큰 수를 담는다
        extra_body={'cache_prompt': cache},        # llama.cpp에서 캐시를 끄는 옵션
        messages=[{'role': 'user', 'content': prompt}],
    )
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            if first is None:
                first = time.perf_counter() - start    # 첫 글자가 나온 시각
            text += chunk.choices[0].delta.content
        if chunk.usage:
            usage = chunk.usage
    total = time.perf_counter() - start
    out = usage.completion_tokens
    return {
        'ttft': first, 'total': total, 'text': text,
        'in': usage.prompt_tokens, 'out': out,
        'tps': out / total,                        # 전체 시간으로 나눈 속도
        'decode_tps': (out - 1) / (total - first), # 첫 토큰 뒤의 속도
    }
