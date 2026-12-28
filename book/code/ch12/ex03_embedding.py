import numpy as np
import tensorflow as tf
from tensorflow.keras import Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Embedding
from tensorflow.keras.utils import to_categorical

tf.keras.utils.set_random_seed(1)
tokens = np.array([[0, 0, 3, 7, 30]])          # 단어 30개와 채움용 0번

print('원-핫   :', to_categorical(tokens, num_classes=31).shape)
layer = Embedding(input_dim=31, output_dim=4)
vector = layer(tokens)
print('임베딩  :', vector.shape, '/ 파라미터 :', layer.count_params())
print('3번 단어 :', np.array(vector)[0, 2].round(3))

model = Sequential([
    Input(shape=(5,)), Embedding(31, 10), LSTM(16), Dense(1, activation='sigmoid'),
])
for layer in model.layers:
    print(f'{layer.name:<10} {str(layer.output.shape):<14} {layer.count_params()}')
