from client import client, get_model

stream = client.chat.completions.create(
    model=get_model(), temperature=0, max_tokens=100, stream=True,
    messages=[{'role': 'user', 'content': '반도체가 무엇인지 한 문장으로 알려 줘.'}],
)
pieces = []
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        pieces.append(chunk.choices[0].delta.content)
        print(pieces[-1], end='', flush=True)      # 받는 대로 바로 보여 준다
print()
print('조각', len(pieces), '개, 앞부분 :', pieces[:6])
