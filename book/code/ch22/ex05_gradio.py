import gradio as gr
from chatbot import answer

MARK = '\n\n*참고: '

def text_of(content):                              # 화면이 넘겨준 기록에서 글만 꺼낸다
    if not isinstance(content, str):
        content = ''.join(part.get('text', '') for part in content)
    return content.split(MARK)[0]                  # 우리가 붙인 출처는 뺀다

def chat(message, history):
    past = [{'role': h['role'], 'content': text_of(h['content'])} for h in history]
    reply, sources = answer(message, past)
    return f'{reply}{MARK}{sources}*'

demo = gr.ChatInterface(chat, title='별빛도서관 안내',
                        examples=['스터디룸은 어떻게 빌려요?', '일요일에도 열어요?'],
                        cache_examples=False)
demo.launch()                                      # http://127.0.0.1:7860
