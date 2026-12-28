import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input

x = tf.random.stateless_normal((64, 10), seed=(1, 1))
y = tf.reduce_sum(x, axis=1, keepdims=True)

for act in ['sigmoid', 'tanh', 'relu']:
    tf.keras.utils.set_random_seed(1)
    model = Sequential([Input(shape=(10,))])
    for _ in range(8):
        model.add(Dense(32, activation=act))
    model.add(Dense(1))

    with tf.GradientTape() as tape:                  # 계산 과정을 기록한다
        loss = tf.reduce_mean((y - model(x)) ** 2)
    grads = tape.gradient(loss, model.trainable_variables)
    first = float(tf.reduce_mean(tf.abs(grads[0])))     # 첫 층의 기울기
    last = float(tf.reduce_mean(tf.abs(grads[-4])))     # 여덟 번째 층의 기울기
    print(f'{act:8s} 첫 층 {first:.1e} / 여덟째 층 {last:.1e}')
