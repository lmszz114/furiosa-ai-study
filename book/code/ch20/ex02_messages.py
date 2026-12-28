from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from llm import get_llm

llm = get_llm()

#1. 역할 정해 주기
system = SystemMessage('너는 도서관 안내원이다. 한 문장으로만 짧게 답한다.')
print('1)', llm.invoke([system, HumanMessage('안녕? 나는 민수야.')]).content)

#2. 따로 부르면 앞의 말을 모른다
question = HumanMessage('내가 이름을 뭐라고 소개했는지 맞혀 봐.')
print('2)', llm.invoke([system, question]).content)

#3. 지난 대화를 함께 보내면 안다
history = [HumanMessage('안녕? 나는 민수야.'), AIMessage('반가워요, 민수 님.')]
print('3)', llm.invoke([system, *history, question]).content)
