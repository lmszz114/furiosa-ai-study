from langchain.agents import create_agent
from langchain.agents.middleware import wrap_tool_call
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langgraph.errors import GraphRecursionError
from llm import get_llm

@tool
def count_loans(member: int) -> int:
    """회원 번호를 받아 빌려 간 책의 수를 알려 준다."""
    loans = {101: 3, 102: 0}
    if member not in loans:
        raise ValueError(f'{member}번은 없는 회원 번호입니다')
    return loans[member]

@tool
def check_seat() -> str:
    """열람실에 빈자리가 있는지 확인한다."""
    return '아직 확인 중입니다. 다시 확인하세요.'   # 끝나지 않는 도구

@wrap_tool_call
def explain_error(request, handler):               # 도구의 오류를 모델에게 알려 준다
    try:
        return handler(request)
    except Exception as error:
        call_id = request.tool_call['id']
        return ToolMessage(f'도구 오류: {error}', tool_call_id=call_id)

RULE = ('반드시 도구를 써서 한 문장으로 답한다. '
        '도구가 다시 하라고 하면 다시 부른다.')

def run(question, tools, **options):
    agent = create_agent(get_llm(), tools, system_prompt=RULE, **options)
    try:
        result = agent.invoke({'messages': [('user', question)]},
                              {'recursion_limit': 9})
        return result['messages'][-1].content
    except GraphRecursionError:
        return '중단: 정한 횟수 안에 끝내지 못했다'
    except Exception as error:
        return f'프로그램이 멈춤: {type(error).__name__}: {error}'

question = '회원 번호 205번은 책을 몇 권 빌려 갔어?'
print('1)', run(question, [count_loans]))
print('2)', run(question, [count_loans], middleware=[explain_error]))
print('3)', run('빈자리가 있어?', [check_seat]))
