import numpy as np
from llm import get_embeddings

question = '반납이 연체되면 불이익이 있나요?'
docs = ['늦게 돌려주면 늦은 날수만큼 새로 빌릴 수 없다.',
        '돌려줄 날이 지나기 전이라면 한 번만 7일 늘릴 수 있다.',
        '책을 빨리 읽는 방법을 알려 주는 강좌를 연다.',
        '주차장은 40대까지 댈 수 있고 처음 2시간은 무료다.']

model = get_embeddings()
q = np.array(model.embed_query(question))
d = np.array(model.embed_documents(docs))
print('모양 :', q.shape, d.shape, '/ 벡터의 길이 :', np.linalg.norm(q).round(3))

similarity = d @ q                                 # 곱해서 더한 값이 유사도다
for i in similarity.argsort()[::-1]:
    print(f'{similarity[i]:.3f}  {docs[i]}')
