from llm import get_llm

llm = get_llm()
question = '별빛도서관에서 책을 늦게 돌려주면 연체료가 얼마야?'
print('[그냥 묻기]\n' + llm.invoke(question + ' 두 문장 안으로 답해.').content)

text = open('./data/library/02_대출규정.txt', encoding='utf-8').read()
prompt = f'''다음 자료만 보고 두 문장 안으로 답해. 자료에 없으면 모른다고 답해.

[자료]
{text}

[질문]
{question}'''
print('\n[자료와 함께 묻기]\n' + llm.invoke(prompt).content)
