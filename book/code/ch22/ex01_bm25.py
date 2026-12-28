from kiwipiepy import Kiwi
from rank_bm25 import BM25Okapi

texts = ['삼성전자는 반도체를 생산하는 기업이다.',
         '삼성전자는 갤럭시 스마트폰을 판매한다.',
         'SK하이닉스는 메모리 반도체를 생산한다.',
         '엔비디아는 인공지능 연산용 GPU를 설계한다.',
         '애플은 아이폰을 개발하는 기업이다.',
         '테슬라는 전기자동차를 제조한다.']
question = '삼성전자의 반도체 사업'
kiwi = Kiwi()

def by_space(text):
    return text.split()

def by_kiwi(text):                                 # 뜻이 있는 품사만 남긴다
    return [t.form for t in kiwi.tokenize(text)
            if t.tag[:2] in ('NN', 'VV', 'VA', 'SL', 'SN', 'XR')]

for name, cut in (('공백으로 나누기', by_space), ('형태소로 나누기', by_kiwi)):
    print(f'[{name}] 질문 :', cut(question), '/ 첫 문장 :', cut(texts[0]))
    scores = BM25Okapi([cut(t) for t in texts]).get_scores(cut(question))
    for i in scores.argsort()[::-1][:3]:
        print(f'  {scores[i]:.2f}  {texts[i]}')
