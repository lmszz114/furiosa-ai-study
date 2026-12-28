"""19장 그림 생성: python figures.py <Pretendard ttf 폴더>"""
import glob, os, sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in glob.glob(sys.argv[1] + "/Pretendard-*.ttf"): fm.fontManager.addfont(f)
B, R, G, L = "#2a5bd7", "#d9482b", "#8a93a3", "#a9bff0"
plt.rcParams.update({"font.family": "Pretendard", "axes.unicode_minus": False, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": G, "legend.frameon": False})
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../images/ch19/')
os.makedirs(OUT, exist_ok=True)
def save(n): plt.tight_layout(); plt.savefig(OUT + n + '.svg'); plt.close()
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
def box(a, x, y, w, h, t, c=B, fs=9.5, fill='white', tc=None): a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=.08', fc=fill, ec=c, lw=1.4)); a.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=fs, color=tc or '#222')
def arr(a, p, q, c=G): a.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=11, color=c, lw=1.3, shrinkA=0, shrinkB=0))
def canvas(w, h, X, Y): f, a = plt.subplots(figsize=(w, h)); a.set_xlim(0, X); a.set_ylim(0, Y); a.axis('off'); return a
# 1 DataLoader
a = canvas(6.4, 1.8, 12.8, 3.6); box(a, .1, 2.2, 1.7, 1, 'x', G, 11); box(a, .1, .5, 1.7, 1, 'y', G, 11); box(a, 3, 1.3, 2.7, 1.1, 'TensorDataset\n짝을 묶는다', B, 9.5, '#e6edfc'); box(a, 6.7, 1.3, 2.7, 1.1, 'DataLoader\n섞고 자른다', B, 9.5, '#e6edfc')
arr(a, (1.82, 2.7), (2.95, 2.1)); arr(a, (1.82, 1), (2.95, 1.6)); arr(a, (5.72, 1.85), (6.65, 1.85))
for i in range(3): box(a, 10.6, 2.5 - i * 1.15, 2, .9, f'배치 {i + 1}', R, 9.5, '#fbe3dc'); arr(a, (9.42, 1.85), (10.55, 2.95 - i * 1.15))
save('loader')
# 2 Dropout 모드
from matplotlib.patches import Circle
a = canvas(6, 2.3, 12, 4.6)
for k, (t, off) in enumerate([('train(): 일부를 끈다', {1, 4}), ('eval(): 모두 쓴다', set())]):
    x0 = .8 + k * 6; a.text(x0 + 2, 4.3, t, ha='center', fontsize=10.5, color=[R, B][k], weight='bold'); L1 = [(x0, .6 + i * .75) for i in range(5)]; L2 = [(x0 + 4, 1 + i) for i in range(3)]
    for i, p in enumerate(L1):
        for q in L2:
            if i not in off: a.plot([p[0], q[0]], [p[1], q[1]], color=L, lw=.9, zorder=1)
        a.add_patch(Circle(p, .26, fc='white' if i in off else '#e6edfc', ec='#bbb' if i in off else B, lw=1.4, ls='--' if i in off else '-', zorder=2))
    for q in L2: a.add_patch(Circle(q, .26, fc='#e6edfc', ec=B, lw=1.4, zorder=2))
save('dropout')
# 3 조기 종료(실제 훈련 기록)
h = np.loadtxt(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'history.txt'))  # ex03_train.py의 훈련, 검증 loss
e = np.arange(1, len(h) + 1); b = h[:, 1].argmin(); f, ax = plt.subplots(figsize=(5.4, 2.7)); ax.plot(e, h[:, 0], color=B, lw=1.4, label='훈련 loss'); ax.plot(e, h[:, 1], color=R, lw=1.4, label='검증 loss'); ax.axvline(b + 1, color=G, ls=':'); ax.text(b, 7600, f'가장 좋은 순간\n{b + 1}번째 ', ha='right', fontsize=9, color=G); ax.set(xlabel='epoch', ylabel='MSE', ylim=(0, 10000)); ax.legend(); save('early')
