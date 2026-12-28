"""12장 그림 생성: python figures.py <Pretendard ttf 폴더>"""
import glob, os, sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in glob.glob(sys.argv[1] + "/Pretendard-*.ttf"): fm.fontManager.addfont(f)
B, R, G, L = "#2a5bd7", "#d9482b", "#8a93a3", "#a9bff0"
plt.rcParams.update({"font.family": "Pretendard", "axes.unicode_minus": False, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": G, "legend.frameon": False})
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../images/ch12/')
os.makedirs(OUT, exist_ok=True)
def save(n): plt.tight_layout(); plt.savefig(OUT + n + '.svg'); plt.close()
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
def box(a, x, y, w, h, t, c=B, fs=9.5, fill='white', tc=None): a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=.08', fc=fill, ec=c, lw=1.4)); a.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=fs, color=tc or '#222')
def arr(a, p, q, c=G): a.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=11, color=c, lw=1.3, shrinkA=0, shrinkB=0))
def canvas(w, h, X, Y): f, a = plt.subplots(figsize=(w, h)); a.set_xlim(0, X); a.set_ylim(0, Y); a.axis('off'); return a
# 1 임베딩은 표에서 꺼내기
a = canvas(6.8, 2.7, 13.6, 5.4); rng = np.random.default_rng(3)
for i, (w, n) in enumerate([('나는', 5), ('김밥을', 9), ('먹었다', 3)]): box(a, .1, 3.9 - i * 1.5, 1.8, .9, w, G); a.text(2.75, 4.35 - i * 1.5, n, ha='center', va='center', fontsize=12); arr(a, (1.95, 4.35 - i * 1.5), (2.45, 4.35 - i * 1.5))
for r in range(10):
    hot = r in (3, 5, 9); y = 4.55 - r * .46; a.text(4.75, y + .2, r, ha='right', va='center', fontsize=8.5, color=R if hot else G)
    for c in range(4): a.add_patch(Rectangle((5 + c * .8, y), .8, .42, fc='#fbe3dc' if hot else 'white', ec=G, lw=.7)); a.text(5.4 + c * .8, y + .2, f'{rng.uniform(-1, 1):.1f}', ha='center', va='center', fontsize=7.5)
a.text(6.6, 5.15, '단어마다 한 줄씩 가진 표', ha='center', fontsize=9.5); arr(a, (8.4, 2.6), (9.3, 2.6)); box(a, 9.5, 1.8, 3.8, 1.6, '5번, 9번, 3번 줄을\n꺼내면 (3, 4)', B, 9.5, '#e6edfc'); save('embedding')
