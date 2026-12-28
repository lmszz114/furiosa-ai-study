"""1장 그림 생성: python figures.py <Pretendard ttf 폴더>"""
import glob, os, sys
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Circle, Rectangle
for f in glob.glob(sys.argv[1] + '/Pretendard-*.ttf'): fm.fontManager.addfont(f)
B, R, G, L = '#2a5bd7', '#d9482b', '#8a93a3', '#eef3fd'
plt.rcParams.update({'font.family': 'Pretendard', 'axes.unicode_minus': False, 'font.size': 10,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': G, 'legend.frameon': False})
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../images/ch01/')
def save(n): plt.tight_layout(); plt.savefig(OUT + n + '.svg'); plt.close()
def canvas(w, h, xl, yl):
    fig, ax = plt.subplots(figsize=(w, h)); ax.set_xlim(*xl); ax.set_ylim(*yl); ax.set_aspect('equal'); ax.axis('off'); return ax
def arrow(ax, a, b, c=G): ax.annotate('', b, a, arrowprops=dict(arrowstyle='-|>', color=c, lw=1.2, shrinkA=0, shrinkB=0))

# 1 노드 하나
ax = canvas(6, 2.1, (0, 12), (0, 4))
for x, y, r, t, c in [(1.2, 2.6, .6, 'x', 'white'), (6, 2.6, 1.15, 'wx + b', L), (10.8, 2.6, .6, 'ŷ', 'white')]:
    ax.add_patch(Circle((x, y), r, fc=c, ec=B, lw=1.4)); ax.text(x, y, t, ha='center', va='center', fontsize=12)
arrow(ax, (1.8, 2.6), (4.85, 2.6)); arrow(ax, (7.15, 2.6), (10.2, 2.6)); arrow(ax, (6, .55), (6, 1.45))
ax.text(3.3, 2.85, '가중치 w를 곱한다', ha='center', fontsize=9); ax.text(6, .15, '편향 b를 더한다', ha='center', fontsize=9)
ax.text(1.2, 1.55, '입력', ha='center', fontsize=9); ax.text(10.8, 1.55, '예측값', ha='center', fontsize=9); save('node')

# 2 층을 쌓은 신경망
ax = canvas(6, 2.9, (0, 12), (0, 5.8)); cols = [(1.2, 1), (4.2, 4), (7.2, 4), (10.8, 1)]; P = [[(x, 3.3 + (k - (n - 1) / 2) * 1.2) for k in range(n)] for x, n in cols]
for a, b in zip(P, P[1:]):
    for p in a:
        for q in b: ax.plot([p[0], q[0]], [p[1], q[1]], c='#b9c1d0', lw=.8, zorder=1)
for i, c in enumerate(P):
    for p in c: ax.add_patch(Circle(p, .42, fc='white' if i in (0, 3) else L, ec=B, lw=1.3, zorder=2))
for (x, _), t in zip(cols, ['입력층', '은닉층 1', '은닉층 2', '출력층']): ax.text(x, .25, t, ha='center', fontsize=9.5)
save('layers')

# 3 행과 열
ax = canvas(5, 2.7, (0, 10), (0, 5.4))
for r in range(5):
    for c in range(2):
        ax.add_patch(Rectangle((3 + c * 1.9, 3.7 - r * .8), 1.9, .8, fc=L if r == 1 else 'white', ec=B, lw=1)); ax.text(3.95 + c * 1.9, 4.1 - r * .8, [r + 1, r + 6][c], ha='center', va='center')
ax.text(3.95, 4.75, '피처 1', ha='center', fontsize=9.5); ax.text(5.85, 4.75, '피처 2', ha='center', fontsize=9.5)
ax.text(2.8, 3.3, '행 = 데이터 하나', ha='right', va='center', fontsize=9.5); ax.text(7, 2.9, '행 5개, 열 2개\nshape는 (5, 2)\ninput_dim은 2', va='center', fontsize=9.5); save('table')

# 4 학습 과정과 5 잡음 데이터의 직선
import tensorflow as tf
def linear(x, y, marks, seed=1):
    tf.keras.utils.set_random_seed(seed)
    m = tf.keras.Sequential([tf.keras.Input((1,)), tf.keras.layers.Dense(1)]); m.compile(loss='mse', optimizer=tf.keras.optimizers.Adam(0.1)); done, out = 0, []
    for k in marks:
        if k > done: m.fit(x, y, epochs=k - done, verbose=0); done = k
        w, b = m.get_weights(); out.append((k, float(w[0, 0]), float(b[0]), m.evaluate(x, y, verbose=0)))
    return out
x = np.arange(1., 7); H = linear(x, x, [0, 5, 20, 300])
fig, ax = plt.subplots(1, 4, figsize=(7.4, 2.2), sharey=True)
for a, (k, w, b, l) in zip(ax, H):
    print(k, round(w, 3), round(b, 3), round(l, 4)); a.scatter(x, x, c=B, s=14, zorder=3); a.plot(x, w * x + b, c=R); a.set_title(f'{k}번 (loss {l:.2f})', fontsize=9.5); a.set_xticks([1, 3, 5])
save('learning')
x = np.arange(1., 6); y = np.array([1., 2, 4, 3, 5]); w, b = np.polyfit(x, y, 1); print('최적 직선', w, b, np.mean((y - w * x - b)**2))
plt.figure(figsize=(4.8, 2.7)); plt.vlines(x, y, w * x + b, color=G, lw=1); plt.scatter(x, y, c=B, zorder=3, label='실제값'); plt.plot(x, w * x + b, c=R, label='예측선')
plt.xticks(x); plt.xlabel('x'); plt.ylabel('y'); plt.legend(); save('noise')
x = np.arange(1., 7); y = np.array([1., 2, 3, 5, 4, 6]); w, b = np.polyfit(x, y, 1); print('batch 데이터 최저', np.mean((y - w * x - b)**2))
