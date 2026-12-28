from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from llm import get_llm

@tool
def book_room(date: str, hours: int) -> str:
    """스터디룸을 예약한다. date는 YYYY-MM-DD, hours는 이용 시간이다."""
    print('   (실제로 예약했다)')
    return f'{date} {hours}시간 예약 완료'

agent = create_agent(
    get_llm(), [book_room], checkpointer=InMemorySaver(),
    system_prompt='스터디룸 예약을 돕는다. 한 문장으로 답한다.',
    middleware=[HumanInTheLoopMiddleware(
        interrupt_on={'book_room': {'allowed_decisions': ['approve', 'reject']}})])

def ask(room, decision):
    config = {'configurable': {'thread_id': room}}
    text = '2027-01-09에 스터디룸을 2시간 예약해 줘.'
    result = agent.invoke({'messages': [('user', text)]}, config)
    request = result['__interrupt__'][0].value['action_requests'][0]
    print('확인 요청 :', request['name'], request['args'], '->', decision['type'])
    result = agent.invoke(Command(resume={'decisions': [decision]}), config)
    print('   답 :', result['messages'][-1].content)

ask('A', {'type': 'approve'})
ask('B', {'type': 'reject', 'message': '담당자가 거절해서 예약하지 않았다.'})
