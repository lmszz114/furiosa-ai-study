from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from llm import get_llm
from tools import add_days, search_library

tools = [search_library, add_days]
llm = get_llm()
llm_with_tools = llm.bind_tools(tools)

def build(model):
    def chatbot(state: MessagesState):
        return {'messages': [model.invoke(state['messages'])]}

    builder = StateGraph(MessagesState)
    builder.add_node('chatbot', chatbot)
    builder.add_node('tools', ToolNode(tools))
    builder.add_edge(START, 'chatbot')
    builder.add_conditional_edges('chatbot', tools_condition)
    builder.add_edge('tools', 'chatbot')
    return builder.compile()

question = ('안내문을 찾아보고 한 문장으로 답해. '
            '별빛도서관에서 컬러 인쇄는 한 장에 얼마야?')
for name, model in (('도구를 묶은 모델', llm_with_tools), ('묶지 않은 모델', llm)):
    messages = build(model).invoke({'messages': [('user', question)]})['messages']
    print(f'[{name}]', ' -> '.join(m.type for m in messages))
    print('  ', messages[-1].content)
