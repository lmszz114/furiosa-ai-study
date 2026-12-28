from typing import Literal, TypedDict
from pydantic import BaseModel, Field
from langgraph.graph import END, START, StateGraph
from llm import get_llm

class State(TypedDict):
    question: str
    kind: str
    answer: str

class Kind(BaseModel):
    """질문의 종류"""
    kind: Literal['인사', '계산', '질문'] = Field(description='질문의 종류')

llm = get_llm()

def classify(state: State):
    result = llm.with_structured_output(Kind).invoke(
        f'말: "{state["question"]}"\n이 말의 종류(kind)를 골라 JSON으로 답해.\n'
        '인사: 인사말 / 계산: 더하거나 곱해야 답이 나오는 말 / 질문: 나머지')
    return {'kind': result.kind}

def calculate(state: State):                       # 계산은 파이썬에 맡긴다
    formula = llm.invoke(
        '질문을 계산식으로 바꿔 줘. 식만 답해.\n'
        '질문: 2천원짜리 빵 3개는 얼마야?\n식: 2000 * 3\n'
        f'질문: {state["question"]}\n식:').content.strip()
    if not set(formula) <= set('0123456789+-*/(). '):    # 숫자와 기호만 허락한다
        return {'answer': f'계산할 수 없는 식입니다: {formula}'}
    return {'answer': f'{formula} = {eval(formula)}'}

def greet(state: State):
    return {'answer': '안녕하세요! 무엇을 도와드릴까요?'}

def general(state: State):
    return {'answer': llm.invoke(state['question'] + ' 한 문장으로 답해.').content}

builder = StateGraph(State)
for name, node in (('classify', classify), ('calculate', calculate),
                   ('greet', greet), ('general', general)):
    builder.add_node(name, node)
builder.add_edge(START, 'classify')
builder.add_conditional_edges(
    'classify', lambda state: state['kind'],
    {'인사': 'greet', '계산': 'calculate', '질문': 'general'})
for name in ('calculate', 'greet', 'general'):
    builder.add_edge(name, END)
graph = builder.compile()

if __name__ == '__main__':
    for question in ('안녕!', '3만 7천원짜리 책을 128권 사면 얼마야?',
                     '대한민국의 수도는?'):
        result = graph.invoke({'question': question})
        print(f'[{result["kind"]}] {question}\n   {result["answer"]}')
