from llm import get_llm

question = '새로 연 동네 빵집의 이름을 하나만 지어 줘. 이름만 답해.'
for temperature in (0, 1.5):
    llm = get_llm(temperature)
    print(temperature, ':', [llm.invoke(question).content for _ in range(5)])
