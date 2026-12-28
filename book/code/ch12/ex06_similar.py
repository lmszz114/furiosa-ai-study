import numpy as np
from tensorflow.keras.datasets import imdb
from tensorflow.keras.models import load_model

index = imdb.get_word_index()                  # 단어 -> 번호
names = {i + 3: w for w, i in index.items() if i + 3 < 10000}   # 0~2번은 특수 번호

table = load_model('./save/imdb.keras').layers[0].get_weights()[0]
print('단어 벡터 표 :', table.shape)
unit = table / np.linalg.norm(table, axis=1, keepdims=True)

for word in ('great', 'terrible', 'movie'):
    score = unit @ unit[index[word] + 3]       # 코사인 유사도
    best = [i for i in np.argsort(score)[::-1] if i in names][1:7]
    print(f'{word:<9}:', ', '.join(names[i] for i in best))
