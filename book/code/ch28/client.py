import os
from openai import OpenAI

#1. 같은 컴퓨터에 띄운 추론 서버. 다른 곳에 있으면 LLM_URL만 바꾼다
URL = os.getenv('LLM_URL', 'http://127.0.0.1:8000/v1')
client = OpenAI(base_url=URL, api_key=os.getenv('LLM_KEY', 'EMPTY'))

def get_model():
    return client.models.list().data[0].id         # 지금 서버에 올라온 모델
