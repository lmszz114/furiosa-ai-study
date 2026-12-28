from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from llm import get_llm

prompt = ChatPromptTemplate.from_messages([
    ('system', '너는 {reader}에게 설명하는 선생님이다. 한 문장으로만 답한다.'),
    ('human', '{topic}이 뭐야?'),
])
filled = prompt.invoke({'reader': '초등학생', 'topic': '인공지능'})
for message in filled.to_messages():
    print(message.type, ':', message.content)

chain = prompt | get_llm() | StrOutputParser()     # 왼쪽에서 오른쪽으로 흐른다
for reader in ('초등학생', '컴퓨터공학과 학생'):
    print(f'\n[{reader}]', chain.invoke({'reader': reader, 'topic': '과적합'}))
