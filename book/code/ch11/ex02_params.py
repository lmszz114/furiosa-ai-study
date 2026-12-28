import numpy as np
from tensorflow.keras.layers import GRU, LSTM, Bidirectional, SimpleRNN

x = np.zeros((1, 3, 1), dtype='float32')       # 시점 3개, 특성 1개
for name, layer in [
    ('SimpleRNN(10)', SimpleRNN(10)),
    ('LSTM(10)', LSTM(10)),
    ('GRU(10)', GRU(10)),
    ('Bidirectional(LSTM(10))', Bidirectional(LSTM(10))),
    ('LSTM(10, return_sequences)', LSTM(10, return_sequences=True)),
]:
    out = layer(x)
    shape = str(tuple(out.shape))
    print(f'{name:<27} 출력 {shape:<11} 파라미터 {layer.count_params()}')
