from pathlib import Path
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from llm import get_embeddings

def load_chunks(size=200, overlap=50):
    """도서관 안내문을 불러와 자른다"""
    docs = [Document(page_content=path.read_text(encoding='utf-8'),
                     metadata={'source': path.stem})
            for path in sorted(Path('./data/library').glob('*.txt'))]
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size, chunk_overlap=overlap,
        separators=['\n\n', '\n', '. ', ' ', ''])
    return splitter.split_documents(docs)

def open_db():
    """ex03_store.py가 저장한 DB를 연다"""
    return Chroma(persist_directory='./save/library_db', collection_name='library',
                  embedding_function=get_embeddings())
