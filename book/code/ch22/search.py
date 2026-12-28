from kiwipiepy import Kiwi
from rank_bm25 import BM25Okapi
from library import load_chunks, open_db

chunks, db, kiwi = load_chunks(), open_db(), Kiwi()

def by_kiwi(text):
    return [t.form for t in kiwi.tokenize(text)
            if t.tag[:2] in ('NN', 'VV', 'VA', 'SL', 'SN', 'XR')]

def make_bm25(cut):
    bm25 = BM25Okapi([cut(c.page_content) for c in chunks])
    def search(question, k=3):
        order = bm25.get_scores(cut(question)).argsort()[::-1][:k]
        return [chunks[i] for i in order]
    return search

bm25_search = make_bm25(by_kiwi)

def vector_search(question, k=3):
    return db.similarity_search(question, k=k)

def hybrid_search(question, k=3):
    """두 검색의 순위를 점수로 바꿔 더한다(RRF)"""
    score, found = {}, {}
    for search in (bm25_search, vector_search):
        for rank, doc in enumerate(search(question, k=10), start=1):
            text = doc.page_content
            found[text] = doc
            score[text] = score.get(text, 0) + 1 / (60 + rank)
    best = sorted(score, key=score.get, reverse=True)[:k]
    return [found[text] for text in best]
