from llm import get_llm

llm = get_llm()
for question in ('역전파를 한 문장으로 설명해 줘.',
                 '딥러닝에서 쓰는 역전파를 한 문장으로 설명해 줘.'):
    response = llm.invoke(question)
    print('Q.', question)
    print('A.', response.content)
    usage = response.usage_metadata
    print(f'   읽은 토큰 {usage["input_tokens"]} / 쓴 토큰 {usage["output_tokens"]}\n')
