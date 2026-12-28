import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

load_dotenv()                                      # .env에 적어 둔 값을 읽는다
URL = os.getenv('LLM_URL', 'http://localhost:11434/v1')
KEY = os.getenv('LLM_KEY', 'ollama')               # 내 컴퓨터의 모델은 아무 값이나 된다

def get_llm(temperature=0, **options):
    model = os.getenv('LLM_MODEL', 'qwen3:4b-instruct')
    return ChatOpenAI(model=model, base_url=URL, api_key=KEY,
                      temperature=temperature, **options)

def get_embeddings():
    model = os.getenv('EMBED_MODEL', 'qwen3-embedding:0.6b')
    return OpenAIEmbeddings(model=model, base_url=URL, api_key=KEY,
                            check_embedding_ctx_length=False)
