"""4장 그림 생성: python figures.py <Pretendard ttf 폴더>"""
import glob, os, sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in glob.glob(sys.argv[1] + "/Pretendard-*.ttf"): fm.fontManager.addfont(f)
B, R, G, L = "#2a5bd7", "#d9482b", "#8a93a3", "#a9bff0"
plt.rcParams.update({"font.family": "Pretendard", "axes.unicode_minus": False, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": G, "legend.frameon": False})
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../images/ch04/')
os.makedirs(OUT, exist_ok=True)
def save(n): plt.tight_layout(); plt.savefig(OUT + n + '.svg'); plt.close()

import tensorflow as tf
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam

# 1 데이터 3등분
fig, ax = plt.subplots(figsize=(6.4, 1.5)); x0 = 0
for w, c, t in [(60, B, 'train\n가중치를 학습'), (15, '#f0a24a', 'val\n훈련 중 점검'), (25, R, 'test\n마지막에 한 번')]:
    ax.barh(0, w - .6, left=x0, color=c, height=.7); ax.text(x0 + w / 2, 0, t, ha='center', va='center', color='white', fontsize=9.5); x0 += w
ax.axis('off'); save('three')

# 2, 3 과적합 곡선 (ex02, ex04와 같은 조건)
x, y = load_diabetes(return_X_y=True)
x_train, _, y_train, _ = train_test_split(x, y, train_size=0.75, random_state=300)
def curve(rate):
    tf.keras.utils.set_random_seed(1); m = Sequential(); m.add(Dense(128, activation='relu', input_dim=10))
    for _ in range(2):
        if rate: m.add(Dropout(rate))
        m.add(Dense(128, activation='relu'))
    if rate: m.add(Dropout(rate))
    m.add(Dense(1)); m.compile(loss='mse', optimizer=Adam(learning_rate=0.005))
    return m.fit(x_train, y_train, epochs=100, batch_size=16, verbose=0, validation_split=0.2).history
h = curve(0); e = np.arange(1, 101); k = int(np.argmin(h['val_loss'])); print('best', k + 1)
plt.figure(figsize=(5.8, 3)); plt.plot(e[5:], h['loss'][5:], c=B, label='loss (훈련)'); plt.plot(e[5:], h['val_loss'][5:], c=R, label='val_loss (검증)')
plt.axvline(k + 1, c=G, ls='--', lw=1); plt.text(k + 2, 4300, f'{k + 1}번째가 가장 좋다', color='#555', fontsize=9); plt.ylim(1800, 4600)
plt.xlabel('epoch'); plt.ylabel('MSE'); plt.legend(loc='upper right'); save('overfit')
d = curve(0.3); plt.figure(figsize=(5.8, 2.8)); plt.plot(e[5:], h['val_loss'][5:], c=G, label='Dropout 없음'); plt.plot(e[5:], d['val_loss'][5:], c=R, label='Dropout 0.3')
plt.ylim(2600, 3600); plt.xlabel('epoch'); plt.ylabel('val_loss'); plt.legend(); save('dropout')

# 4 드롭아웃 구조
rng = np.random.default_rng(3); fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.6)); ns = [3, 5, 5, 1]
for a, off, t in [(ax[0], {}, '예측: 모든 노드 사용'), (ax[1], {(1, 1), (1, 4), (2, 0), (2, 3)}, '훈련: 일부를 무작위로 끔')]:
    p = {(i, j): (i, j - (n - 1) / 2) for i, n in enumerate(ns) for j in range(n)}
    for (i, j), q in p.items():
        for (u, v), r in p.items():
            if u == i + 1 and (i, j) not in off and (u, v) not in off: a.plot([q[0], r[0]], [q[1], r[1]], c=L, lw=.7, zorder=1)
    for n, q in p.items(): a.scatter(*q, s=150, c='white' if n in off else B, edgecolors=G if n in off else B, linestyles='--' if n in off else '-', zorder=2)
    a.set_title(t, fontsize=10.5); a.axis('off')
save('dropnodes')
