from tensorflow.keras.layers import TextVectorization

docs = ['나는 지금 진짜 진짜 맛있는 김밥을 먹었다.',
        '나는 어제 맛있는 라면을 먹었다!']

vec = TextVectorization()                      # 문장부호를 지우고 공백으로 나눈다
vec.adapt(docs)                                # 단어장을 만든다
words = vec.get_vocabulary()
for i, word in enumerate(words):
    print(i, str(word) or '(빈칸)', end='  ')
print()
print(vec(docs).numpy())
print(vec(['나는 내일 김밥을 먹는다']).numpy())
