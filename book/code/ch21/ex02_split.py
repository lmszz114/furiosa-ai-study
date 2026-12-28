from pathlib import Path
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

#1. 불러오기: 글과 출처를 함께 담는다
docs = [Document(page_content=path.read_text(encoding='utf-8'),
                 metadata={'source': path.stem})
        for path in sorted(Path('./data/library').glob('*.txt'))]
print('문서 길이 :', [len(doc.page_content) for doc in docs])

#2. 자르기: 문단, 줄, 문장, 단어 순서로 자를 자리를 찾는다
splitter = RecursiveCharacterTextSplitter(
    chunk_size=200, chunk_overlap=50, separators=['\n\n', '\n', '. ', ' ', ''])
chunks = splitter.split_documents(docs)
print('조각 수 :', len(chunks), '/ 길이 :', [len(c.page_content) for c in chunks])

for chunk in chunks[5:8]:
    print(f'\n[{chunk.metadata["source"]}]\n{chunk.page_content}')
