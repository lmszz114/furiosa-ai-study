import time
from operator import add
from typing import Annotated, TypedDict
from langgraph.graph import END, START, StateGraph

def build(State):
    def search(state):
        time.sleep(1)                              # 웹 검색에 1초가 걸린다고 하자
        return {'found': ['검색 결과']}

    def analyze(state):
        time.sleep(1)                              # 분석에도 1초
        return {'found': ['분석 결과']}

    def merge(state):
        return {'answer': ' + '.join(state['found'])}

    builder = StateGraph(State)
    for node in (search, analyze, merge):
        builder.add_node(node)                     # 함수 이름이 노드 이름이 된다
    builder.add_edge(START, 'search')
    builder.add_edge(START, 'analyze')
    builder.add_edge(['search', 'analyze'], 'merge')     # 둘 다 끝나면 합친다
    builder.add_edge('merge', END)
    return builder.compile()

class Good(TypedDict):
    found: Annotated[list, add]                    # 합치는 규칙이 있다
    answer: str

class Bad(TypedDict):
    found: list                                    # 규칙이 없다
    answer: str

start = time.time()
print(build(Good).invoke({'found': []})['answer'], f'/ {time.time() - start:.1f}초')
try:
    build(Bad).invoke({'found': []})
except Exception as error:
    print(type(error).__name__, ':', str(error).split('\n')[0])
