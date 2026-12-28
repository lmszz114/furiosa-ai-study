import numpy as np
from tensorflow.keras.layers import (
    LSTM, Conv1D, Conv2D, Dense, Embedding, Flatten, GlobalAveragePooling2D, Reshape,
)

def show(name, layer, shape):
    out = layer(np.zeros((2,) + shape))        # 샘플 2개를 넣어 본다
    print(f'{name:<26} {str((2,) + shape):<16} -> {tuple(out.shape)}')

show('Dense(5)', Dense(5), (8,))
show('Conv2D(5, 3)', Conv2D(5, 3), (28, 28, 1))
show('LSTM(5)', LSTM(5), (10, 8))
show('LSTM(5, return_sequences)', LSTM(5, return_sequences=True), (10, 8))
show('Conv1D(5, 3)', Conv1D(5, 3), (10, 8))
show('Embedding(100, 5)', Embedding(100, 5), (10,))
show('Flatten()', Flatten(), (13, 13, 32))
show('GlobalAveragePooling2D()', GlobalAveragePooling2D(), (13, 13, 32))
show('Reshape((169, 32))', Reshape((169, 32)), (13, 13, 32))
