from operator import add
from typing import Annotated, TypedDict
from langgraph.graph import END, START, StateGraph
from llm import get_llm

LIMIT, MAX_TRY = 15, 4

class State(TypedDict):
    topic: str
    feedback: str
    drafts: Annotated[list, add]

def write(state: State):
    prompt = f'{state["topic"]}의 홍보 문구를 이모지 없이 한 줄만 써 줘.'
    if state.get('feedback'):
        prompt += f'\n지난 문구: {state["drafts"][-1]}\n고칠 점: {state["feedback"]}'
    return {'drafts': [get_llm(0.7, seed=1).invoke(prompt).content.strip('" \n')]}

def check(state: State):                           # 글자 수는 파이썬이 정확히 센다
    length = len(state['drafts'][-1])
    ok = length <= LIMIT
    return {'feedback': '' if ok else f'{length}자다. {LIMIT}자 이하로 훨씬 짧게 줄여.'}

def route(state: State):
    done = not state['feedback'] or len(state['drafts']) >= MAX_TRY
    return END if done else 'write'

builder = StateGraph(State)
builder.add_node('write', write)
builder.add_node('check', check)
builder.add_edge(START, 'write')
builder.add_edge('write', 'check')
builder.add_conditional_edges('check', route, ['write', END])
graph = builder.compile()

result = graph.invoke({'topic': '겨울 파이썬 강좌', 'drafts': []})
for i, draft in enumerate(result['drafts'], start=1):
    print(f'{i}번째 ({len(draft)}자) {draft}')
print('통과' if not result['feedback'] else '횟수를 다 썼다')
