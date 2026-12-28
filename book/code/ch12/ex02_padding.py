from tensorflow.keras.utils import pad_sequences

x = [[2, 3], [4, 5, 6], [7, 8, 9, 10, 11, 12]]
print(pad_sequences(x, maxlen=5))
print(pad_sequences(x, maxlen=5, padding='post', truncating='post'))
