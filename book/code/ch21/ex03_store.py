import shutil
from langchain_chroma import Chroma
from library import load_chunks
from llm import get_embeddings

PATH = './save/library_db'
shutil.rmtree(PATH, ignore_errors=True)            # 겹쳐 쌓이지 않게 지운다

#1. 저장
chunks = load_chunks()
db = Chroma.from_documents(
    chunks, get_embeddings(), persist_directory=PATH, collection_name='library',
    collection_metadata={'hnsw:space': 'cosine'})  # 코사인 거리로 비교한다
print('저장한 조각 :', len(db.get()['ids']))

#2. 검색: 거리가 작을수록 비슷하다
question = '반납이 늦으면 벌금을 내야 하나요?'
for doc, distance in db.similarity_search_with_score(question, k=3):
    print(f'\n거리 {distance:.3f} [{doc.metadata["source"]}]\n{doc.page_content}')
