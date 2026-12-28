from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from ex04_rewrite import rewrite
from llm import get_llm
from search import hybrid_search

RULE = '''너는 별빛도서관 안내원이다. 규칙을 지켜 두 문장 안으로 답한다.
1. 인사에는 자연스럽게 인사한다.
2. 도서관에 관한 질문은 [자료]만 근거로 답한다.
3. [자료]에 답이 없으면 "안내문에서 찾을 수 없습니다."라고 답한다.

[자료]
'''
llm = get_llm()

def answer(message, history):
    """history는 {'role': ..., 'content': ...}의 목록이다"""
    kind = {'user': HumanMessage, 'assistant': AIMessage}
    past = [kind[h['role']](h['content']) for h in history[-6:]]   # 최근 세 번의 대화
    query = rewrite(message, past) if past else message
    docs = hybrid_search(query)
    context = '\n\n'.join(doc.page_content for doc in docs)
    reply = llm.invoke([SystemMessage(RULE + context), *past, HumanMessage(message)])
    sources = ', '.join(sorted({doc.metadata['source'] for doc in docs}))
    return reply.content, sources

if __name__ == '__main__':
    history = []
    for message in ('안녕하세요', '스터디룸은 몇 명까지 쓸 수 있어요?',
                    '요금은요?', '관장님 성함이 어떻게 돼요?'):
        reply, sources = answer(message, history)
        print(f'나   : {message}\n안내 : {reply}\n       ({sources})')
        history += [{'role': 'user', 'content': message},
                    {'role': 'assistant', 'content': reply}]
