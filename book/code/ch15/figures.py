"""15장 그림 생성: python figures.py <Pretendard ttf 폴더>"""
import glob, os, sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in glob.glob(sys.argv[1] + "/Pretendard-*.ttf"): fm.fontManager.addfont(f)
B, R, G, L = "#2a5bd7", "#d9482b", "#8a93a3", "#a9bff0"
plt.rcParams.update({"font.family": "Pretendard", "axes.unicode_minus": False, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": G, "legend.frameon": False})
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../images/ch15/')
os.makedirs(OUT, exist_ok=True)
def save(n): plt.tight_layout(); plt.savefig(OUT + n + '.svg'); plt.close()
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
def box(a, x, y, w, h, t, c=B, fs=9.5, fill='white', tc=None): a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=.08', fc=fill, ec=c, lw=1.4)); a.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=fs, color=tc or '#222')
def arr(a, p, q, c=G): a.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=11, color=c, lw=1.3, shrinkA=0, shrinkB=0))
def canvas(w, h, X, Y): f, a = plt.subplots(figsize=(w, h)); a.set_xlim(0, X); a.set_ylim(0, Y); a.axis('off'); return a
# 1 5겹
a = canvas(6.2, 2.7, 12.4, 5.4)
for i in range(5):
    y = 3.9 - i * .85; a.text(.1, y + .32, f'{i + 1}회차', va='center', fontsize=10)
    for j in range(5): box(a, 1.6 + j * 1.75, y, 1.6, .65, '평가' if i == j else '훈련', R if i == j else B, 9.5, '#fbe3dc' if i == j else '#e6edfc')
    arr(a, (10.35, y + .32), (10.85, y + .32)); a.text(11, y + .32, f'점수 {i + 1}', va='center', fontsize=10)
a.text(5.9, 5, '전체 데이터를 다섯 조각으로 나눈다', ha='center', fontsize=10, color=G); save('kfold')
# 2 올바른 순서
a = canvas(6.4, 1.9, 12.8, 3.8)
box(a, .2, 2.5, 9.6, 1, '훈련 데이터: 교차검증으로 모델과 설정을 고른다', B, 10.5, '#e6edfc'); box(a, 10, 2.5, 2.6, 1, '평가 데이터', R, 10.5, '#fbe3dc')
arr(a, (5, 2.45), (5, 1.45)); box(a, 1.8, .4, 6.4, 1, '고른 설정으로 전체를 다시 훈련', B, 10); arr(a, (8.25, .9), (9.95, .9)); box(a, 10, .4, 2.6, 1, '마지막에 한 번', R, 10); arr(a, (11.3, 2.45), (11.3, 1.45), R); save('order')
# 3 세 가지 탐색
r = np.random.default_rng(4); g = np.array([(i, j) for i in range(6) for j in range(6)]); f, ax = plt.subplots(1, 3, figsize=(6.8, 2.5))
p = r.permutation(36); ax[0].scatter(*g.T, s=60, color=B); ax[1].scatter(*g.T, s=60, color='#dfe4ec'); ax[1].scatter(*g[p[:10]].T, s=60, color=B)
for k, (n, z) in enumerate([(36, 18), (12, 60), (4, 150)]): ax[2].scatter(*g[p[:n]].T, s=z, color=[L, '#6f93e6', B][k])
for a, t in zip(ax, ['Grid: 모두 시험', 'Random: 뽑아서 시험', 'Halving: 남은 후보에 집중']): a.set_title(t, fontsize=10); a.set_xticks([]); a.set_yticks([]); a.set(xlim=(-.7, 5.7), ylim=(-.7, 5.7)); [s.set_visible(False) for s in a.spines.values()]
save('search')
