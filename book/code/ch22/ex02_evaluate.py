from search import bm25_search, hybrid_search, make_bm25, vector_search

# 질문과 정답 조각에 반드시 들어 있어야 할 글
exam = [
    ('반납이 늦으면 벌금을 내나요?', '연체료는 받지 않는다'),
    ('책은 한 번에 몇 권까지 빌려요?', '일반 회원은 한 번에 7권'),
    ('며칠 더 보고 싶은데 방법이 있나요?', '한 번만 7일 늘릴'),
    ('빌린 책을 분실했어요', '같은 책을 사서'),
    ('누가 먼저 빌려 간 책을 맡아 놓을 수 있나요?', '3권까지 예약'),
    ('일요일은 몇 시에 닫아요?', '일요일은 오전 10시부터'),
    ('도서관 휴관일이 언제예요?', '넷째 주 월요일'),
    ('카드를 새로 만들려면 얼마예요?', '2,000원'),
    ('차를 가져가도 되나요?', '40대까지'),
    ('와이파이 비밀번호 알려 주세요', 'Starlight-Free'),
    ('Starlight-Free가 뭐예요?', 'Starlight-Free'),
    ('여럿이 모여 공부할 방이 있나요?', '6인실 4개'),
    ('컬러 출력은 얼마예요?', '컬러는 한 장에 300원'),
    ('도시락 먹을 곳이 있나요?', '지하 1층 휴게실'),
    ('성인이 코딩을 배울 수 있나요?', '첫걸음 파이썬'),
    ('강좌를 취소하면 환불되나요?', '교재비를 모두 돌려준다'),
]

def evaluate(search):
    first, hit, missed = 0, 0, []
    for question, answer in exam:
        found = [answer in doc.page_content for doc in search(question, k=3)]
        first += found[0]
        hit += any(found)
        if not any(found):
            missed.append(question)
    return first, hit, missed

if __name__ == '__main__':
    for name, search in (('BM25(공백)', make_bm25(str.split)),
                         ('BM25(형태소)', bm25_search),
                         ('벡터', vector_search), ('하이브리드', hybrid_search)):
        first, hit, missed = evaluate(search)
        print(f'{name} : 1등 {first}/{len(exam)}, 3등 안 {hit}/{len(exam)}')
        print('   놓친 질문 :', missed)
