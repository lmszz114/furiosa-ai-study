"""17장 그림 생성: python figures.py <Pretendard ttf 폴더>"""
import glob, os, sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in glob.glob(sys.argv[1] + "/Pretendard-*.ttf"): fm.fontManager.addfont(f)
B, R, G, L = "#2a5bd7", "#d9482b", "#8a93a3", "#a9bff0"
plt.rcParams.update({"font.family": "Pretendard", "axes.unicode_minus": False, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": G, "legend.frameon": False})
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../images/ch17/')
os.makedirs(OUT, exist_ok=True)
def save(n): plt.tight_layout(); plt.savefig(OUT + n + '.svg'); plt.close()
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
def box(a, x, y, w, h, t, c=B, fs=9.5, fill='white', tc=None): a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=.08', fc=fill, ec=c, lw=1.4)); a.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=fs, color=tc or '#222')
def arr(a, p, q, c=G): a.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=11, color=c, lw=1.3, shrinkA=0, shrinkB=0))
def canvas(w, h, X, Y): f, a = plt.subplots(figsize=(w, h)); a.set_xlim(0, X); a.set_ylim(0, Y); a.axis('off'); return a
# 1 계산 그래프
a = canvas(6.4, 2.6, 12.8, 5.2)
for y, t in [(3.6, 'w₁ = 0.1'), (1.2, 'w₂ = 0.1')]: box(a, .2, y, 2.2, .9, t, B, 10, '#e6edfc')
box(a, 4.6, 2.4, 2.6, .9, 'ŷ = 0.3', G, 10.5); box(a, 9.6, 2.4, 2.8, .9, 'loss = 0.49', G, 10.5)
arr(a, (2.45, 4.15), (4.55, 3.1)); arr(a, (2.45, 1.75), (4.55, 2.7)); arr(a, (7.25, 3), (9.55, 3)); a.text(3.75, 3.85, '× 1', fontsize=9.5, color=G); a.text(3.1, 2.4, '× 2', fontsize=9.5, color=G); a.text(8.4, 3.15, '예측', ha='center', fontsize=9, color=G)
arr(a, (9.55, 2.65), (7.25, 2.65), R); a.text(8.4, 2.15, '미분', ha='center', fontsize=9, color=R)
arr(a, (4.55, 3.4), (2.45, 4.4), R); arr(a, (4.55, 2.45), (2.45, 1.4), R); a.text(1.3, 4.7, '기울기 -1.4', ha='center', fontsize=9.5, color=R); a.text(1.3, .7, '기울기 -2.8', ha='center', fontsize=9.5, color=R); save('graph')
# 2 다섯 단계
a = canvas(6.8, 2.1, 13.6, 4.2); S = [('zero_grad()', '지운다'), ('model(x)', '예측한다'), ('criterion()', '채점한다'), ('backward()', '기울기를\n구한다'), ('step()', '고친다')]
for i, (s, t) in enumerate(S):
    x = .1 + i * 2.75; box(a, x, 2.3, 2.3, 1, s, R if i > 2 else B, 9.5, '#fbe3dc' if i > 2 else '#e6edfc'); a.text(x + 1.15, 1.95, t, ha='center', va='top', fontsize=9.5)
    if i < 4: arr(a, (x + 2.33, 2.8), (x + 2.72, 2.8))
a.plot([12.25, 12.25, 1.25, 1.25], [3.32, 3.85, 3.85, 3.4], color=G, lw=1.2); arr(a, (1.25, 3.6), (1.25, 3.32)); a.text(6.7, 3.92, 'epoch만큼 되풀이', ha='center', va='bottom', fontsize=9, color=G); a.set_ylim(0.6, 4.4); save('loop')
