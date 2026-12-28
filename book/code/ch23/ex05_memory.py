from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from llm import get_llm

llm = get_llm()

def chatbot(state: MessagesState):                 # messages 칸이 준비된 상태
    return {'messages': [llm.invoke(state['messages'])]}

builder = StateGraph(MessagesState)
builder.add_node(chatbot)
builder.add_edge(START, 'chatbot')
graph = builder.compile(checkpointer=InMemorySaver())

def talk(room, text):
    config = {'configurable': {'thread_id': room}}
    result = graph.invoke({'messages': [('user', text)]}, config)
    print(f'[{room}] {text}\n    -> {result["messages"][-1].content}')

talk('A', '내 이름은 민수. 이모지 없이 한 문장으로만 답해 줘.')
talk('A', '내 이름이 뭐야?')
talk('B', '내 이름이 뭐야? 모르면 "모른다"라고만 답해 줘.')
saved = graph.get_state({'configurable': {'thread_id': 'A'}})
print('A방에 쌓인 메시지 :', len(saved.values['messages']))
