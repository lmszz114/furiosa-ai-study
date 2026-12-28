from search import db

questions = ['반납이 늦으면 벌금을 내나요?', '컬러 출력은 얼마예요?',
             '카드를 새로 만들려면 얼마예요?', '도서관장 이름이 뭐예요?',
             '내일 비가 오나요?', '안녕하세요']
for question in questions:
    doc, distance = db.similarity_search_with_score(question, k=1)[0]
    title = doc.page_content.split('\n')[0]
    print(f'유사도 {1 - distance:.3f}  {question} -> {title[:20]}')
