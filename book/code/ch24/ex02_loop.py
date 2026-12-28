from langchain_core.messages import HumanMessage, SystemMessage
from llm import get_llm
from tools import add_days, search_library

RULE = ('너는 별빛도서관 안내원이다. 도서관에 관한 질문을 받으면 답하기 전에 '
        '반드시 search_library를 부르고 찾은 내용만 근거로 답한다. '
        '날짜는 규정을 확인한 다음 add_days로 구한다. 두 문장 안으로 답한다.')

tools = {t.name: t for t in (search_library, add_days)}
llm = get_llm().bind_tools(list(tools.values()))

messages = [
    SystemMessage(RULE),
    HumanMessage('일반 회원이 2027-01-05에 책을 빌리면 무슨 요일까지 돌려줘야 해?'),
]
for step in range(1, 6):                           # 끝없이 돌지 않게 횟수를 정한다
    reply = llm.invoke(messages)                   # 1) 모델이 판단한다
    messages.append(reply)
    if not reply.tool_calls:                       # 2) 부를 도구가 없으면 끝
        break
    for call in reply.tool_calls:                  # 3) 도구를 실행해 결과를 붙인다
        print(f'{step}. {call["name"]} {call["args"]}')
        messages.append(tools[call['name']].invoke(call))
        print('   ->', messages[-1].content.replace('\n', ' ')[:50])
print('답 :', reply.content)
