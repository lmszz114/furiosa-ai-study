from client import client, get_model
from metrics import read_metrics

model = get_model()

def ask(question):
    client.chat.completions.create(
        model=model, temperature=0, max_tokens=20,
        messages=[{'role': 'user', 'content': question}])

#1. 서버를 켠 뒤로 쌓인 값이므로 요청 앞뒤의 차이를 본다
ask('안녕?')
before = read_metrics()
ask('NPU를 한 문장으로 설명해 줘.')
after = read_metrics()

for name in ['llamacpp:prompt_tokens_total', 'llamacpp:tokens_predicted_total']:
    now = after[name]
    print(f'{name:34} 누적 {now:>6.0f}  이번 {now - before[name]:>4.0f}')
print('처리 중', after['llamacpp:requests_processing'],
      ' 대기 중', after['llamacpp:requests_deferred'])
