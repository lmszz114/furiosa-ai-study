import json
from client import client, get_model

def get_weather(location, unit):
    return f'{location}의 기온은 21도({unit})다.'  # 실제로는 날씨 서비스를 부른다

#1. 모델에게 보여 줄 함수 설명서
tools = [{'type': 'function', 'function': {
    'name': 'get_weather',
    'description': '지역의 현재 날씨를 알려 준다.',
    'parameters': {
        'type': 'object',
        'properties': {
            'location': {'type': 'string', 'description': '지역 이름. 예: 서울'},
            'unit': {'type': 'string', 'enum': ['celsius', 'fahrenheit']},
        },
        'required': ['location', 'unit'],
    }}}]

model = get_model()
for question in ['오늘 판교의 날씨는 어때?', '3 더하기 4는?']:
    for name, choice in [('알아서', 'auto'), ('반드시', 'required')]:
        answer = client.chat.completions.create(
            model=model, temperature=0, max_tokens=100,
            tools=tools, tool_choice=choice,
            messages=[{'role': 'user', 'content': question}],
        ).choices[0]
        print(question, name, '->', end=' ')
        if answer.finish_reason == 'length':
            print('100토큰 안에 끝맺지 못함 :', answer.message.content[:14], '...')
        elif answer.message.tool_calls:
            call = answer.message.tool_calls[0].function
            print(call.name, json.loads(call.arguments))
        else:
            print('답변 :', answer.message.content)
