from langchain.agents import create_agent
from llm import get_llm
from tools import add_days, return_date, search_library

RULE = ('너는 별빛도서관 안내원이다. 도서관에 관한 질문을 받으면 답하기 전에 '
        '반드시 search_library를 부르고 찾은 내용만 근거로 답한다. '
        '날짜는 규정을 확인한 다음 도구로 구한다. 두 문장 안으로 답한다.')

def ask(question, tools):
    agent = create_agent(model=get_llm(), tools=tools, system_prompt=RULE)
    messages = agent.invoke({'messages': [('user', question)]})['messages']
    print('Q.', question)
    for message in messages:
        for call in getattr(message, 'tool_calls', []):
            print('   도구 :', call['name'], call['args'])
    print('A.', messages[-1].content, '\n')

#1. 필요할 때만 도구를 쓴다
ask('안녕하세요', [search_library, add_days])
ask('컬러 인쇄는 한 장에 얼마예요?', [search_library, add_days])

#2. 같은 질문을 도구만 바꿔 묻는다
question = '2027-01-05에 전자책을 빌리면 무슨 요일까지 볼 수 있어요?'
ask(question, [search_library, add_days])
ask(question, [search_library, return_date])
