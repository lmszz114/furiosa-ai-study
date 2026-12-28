from langchain_core.messages import AIMessage, HumanMessage
from llm import get_llm
from search import hybrid_search

history = [HumanMessage('전자책은 몇 권까지 볼 수 있어?'),
           AIMessage('5권까지 21일 동안 볼 수 있습니다.')]
question = '그럼 어린이는?'

PROMPT = '''예)
지난 질문: 주차장은 몇 시까지 해요?
새 질문: 요금은요?
고친 질문: 주차장 요금은 얼마예요?

새 질문에 빠진 말이 있으면 지난 질문에서 채우고 없으면 그대로 적어. 고친 질문만 답해.
지난 질문: {last}
새 질문: {question}
고친 질문:'''

def rewrite(question, history):
    last = [m.content for m in history if isinstance(m, HumanMessage)][-1]
    return get_llm().invoke(PROMPT.format(last=last, question=question)).content

def show(question):
    print('질문 :', question)
    for doc in hybrid_search(question, k=2):
        print('  ', doc.page_content.replace('\n', ' ')[:44])

if __name__ == '__main__':
    show(question)
    show(rewrite(question, history))
