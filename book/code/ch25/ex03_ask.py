from client import client, get_model

model = get_model()
print('모델 :', model)

response = client.chat.completions.create(
    model=model, temperature=0, max_tokens=200,
    messages=[{'role': 'user',
               'content': 'NPU와 GPU의 차이를 두 문장으로 설명해 줘.'}],
)
print('답변 :', response.choices[0].message.content)
print('끝난 이유 :', response.choices[0].finish_reason)
print('토큰 :', response.usage.prompt_tokens, '+', response.usage.completion_tokens)
