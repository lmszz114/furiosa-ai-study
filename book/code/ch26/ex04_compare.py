from openai import OpenAI

#1. 8001번에는 4비트, 8002번에는 2비트 모델을 띄워 두었다
questions = [
    '대한민국의 수도와 가장 큰 섬을 알려 줘. 이름만 답해.',
    '사과 7개 가운데 3개를 먹고 5개를 더 샀다. 몇 개인가? 숫자만 답해.',
    '"어제 비가 와서 소풍을 취소했다"를 영어로 옮겨 줘. 번역문만 답해.',
    '양자화가 무엇인지 초등학생에게 한 문장으로 설명해 줘.',
]
for question in questions:
    print('질문 :', question)
    for name, port in [('4비트', 8001), ('2비트', 8002)]:
        client = OpenAI(base_url=f'http://127.0.0.1:{port}/v1', api_key='EMPTY')
        response = client.chat.completions.create(
            model='model', temperature=0, max_tokens=100,
            messages=[{'role': 'user', 'content': question}])
        print(f'  {name} :', response.choices[0].message.content)
