"""13장 그림 생성: python figures.py <Pretendard ttf 폴더>"""
import glob, os, sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in glob.glob(sys.argv[1] + "/Pretendard-*.ttf"): fm.fontManager.addfont(f)
B, R, G, L = "#2a5bd7", "#d9482b", "#8a93a3", "#a9bff0"
plt.rcParams.update({"font.family": "Pretendard", "axes.unicode_minus": False, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": G, "legend.frameon": False})
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../images/ch13/')
os.makedirs(OUT, exist_ok=True)
def save(n): plt.tight_layout(); plt.savefig(OUT + n + '.svg'); plt.close()
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
def box(a, x, y, w, h, t, c=B, fs=9.5, fill='white', tc=None): a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=.08', fc=fill, ec=c, lw=1.4)); a.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=fs, color=tc or '#222')
def arr(a, p, q, c=G): a.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=11, color=c, lw=1.3, shrinkA=0, shrinkB=0))
def canvas(w, h, X, Y): f, a = plt.subplots(figsize=(w, h)); a.set_xlim(0, X); a.set_ylim(0, Y); a.axis('off'); return a
# 1 여러 갈래 모델
a = canvas(7, 2.7, 14, 5.4)
box(a, .1, 3.3, 2.5, 1.2, '지난 48시간\n(48, 14)', G, 9); box(a, .1, .9, 2.5, 1.2, '예보할 시각\n(4,)', G, 9); box(a, 3.4, 3.3, 1.9, 1.2, 'GRU 32', B, 9.5, '#e6edfc'); box(a, 3.4, .9, 1.9, 1.2, 'Dense 16', B, 9.5, '#e6edfc')
box(a, 6.1, 2.1, 1.9, 1.2, '이어 붙이기\n48', R, 9, '#fbe3dc'); box(a, 8.7, 2.1, 1.7, 1.2, 'Dense 32\n(공용)', B, 9, '#e6edfc'); box(a, 11.2, 3.3, 2.6, 1.2, '갈래 1\n온도', B, 9.5, '#e6edfc'); box(a, 11.2, .9, 2.6, 1.2, '갈래 2\n습도', B, 9.5, '#e6edfc')
for p, q in [((2.6, 3.9), (3.38, 3.9)), ((2.6, 1.5), (3.38, 1.5)), ((5.3, 3.8), (6.08, 2.95)), ((5.3, 1.6), (6.08, 2.45)), ((8, 2.7), (8.68, 2.7)), ((10.4, 2.95), (11.18, 3.8)), ((10.4, 2.45), (11.18, 1.6))]: arr(a, p, q)
save('branches')
