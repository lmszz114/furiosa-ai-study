from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from library import open_db
from llm import get_llm

retriever = open_db().as_retriever(search_kwargs={'k': 3})
prompt = ChatPromptTemplate.from_messages([
    ('system', '너는 별빛도서관 안내원이다. 아래 자료만 근거로 두 문장 안으로 답한다. '
               '자료에 답이 없으면 "안내문에서 찾을 수 없습니다."라고만 답한다.\n\n'
               '[자료]\n{context}'),
    ('human', '{question}'),
])
chain = prompt | get_llm() | StrOutputParser()

def ask(question):
    docs = retriever.invoke(question)                            # 1) 찾는다
    context = '\n\n'.join(doc.page_content for doc in docs)      # 2) 붙인다
    answer = chain.invoke({'context': context, 'question': question})   # 3) 답한다
    return answer, sorted({doc.metadata['source'] for doc in docs})

for question in ('책을 늦게 돌려주면 벌금이 있어?',
                 '토요일 저녁 7시에 가도 열려 있어?',
                 '파이썬 강좌를 들으려면 돈이 얼마나 들어?',
                 '도서관장 이름이 뭐야?'):
    answer, sources = ask(question)
    print(f'Q. {question}\nA. {answer}\n   찾은 문서 : {sources}\n')
