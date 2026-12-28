from operator import add
from typing import Annotated, TypedDict
from langgraph.graph import END, START, StateGraph

#1. 상태: 노드들이 함께 읽고 쓰는 칸
class State(TypedDict):
    text: str                                      # 새 값으로 바뀐다
    log: Annotated[list, add]                      # 새 값을 뒤에 이어 붙인다

#2. 노드: 상태를 받아 바꿀 칸만 돌려주는 함수
def clean(state: State):
    return {'text': state['text'].strip(), 'log': ['공백을 지웠다']}

def shout(state: State):
    return {'text': state['text'] + '!', 'log': ['느낌표를 붙였다']}

#3. 엣지: 순서를 잇는다
builder = StateGraph(State)
builder.add_node('clean', clean)
builder.add_node('shout', shout)
builder.add_edge(START, 'clean')
builder.add_edge('clean', 'shout')
builder.add_edge('shout', END)
graph = builder.compile()

print(graph.invoke({'text': '  안녕하세요 ', 'log': []}))
