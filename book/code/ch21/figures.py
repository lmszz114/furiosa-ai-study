"""21장 그림 생성: python figures.py <Pretendard ttf 폴더>"""
import glob, os, sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in glob.glob(sys.argv[1] + "/Pretendard-*.ttf"): fm.fontManager.addfont(f)
B, R, G, L = "#2a5bd7", "#d9482b", "#8a93a3", "#a9bff0"
plt.rcParams.update({"font.family": "Pretendard", "axes.unicode_minus": False, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": G, "legend.frameon": False})
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../images/ch21/')
os.makedirs(OUT, exist_ok=True)
def save(n): plt.tight_layout(); plt.savefig(OUT + n + '.svg'); plt.close()
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
def box(a, x, y, w, h, t, c=B, fs=9.5, fill='white', tc=None): a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=.08', fc=fill, ec=c, lw=1.4)); a.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=fs, color=tc or '#222')
def arr(a, p, q, c=G): a.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=11, color=c, lw=1.3, shrinkA=0, shrinkB=0))
def canvas(w, h, X, Y): f, a = plt.subplots(figsize=(w, h)); a.set_xlim(0, X); a.set_ylim(0, Y); a.axis('off'); return a
# 1 RAG의 두 단계
a = canvas(6.8, 3.2, 13.6, 6.4)
for y, name, S, c, f in [(4.3, '준비 (한 번)', ['문서', '자르기', '임베딩', '저장'], B, '#e6edfc'), (1.0, '질문할 때마다', ['질문', '검색', '붙이기', '답하기'], R, '#fbe3dc')]:
    a.text(.1, y + 1.5, name, fontsize=9.5, color=c)
    for i, t in enumerate(S):
        x = .1 + i * 3.6; box(a, x, y, 2.4, 1, t, c, 10.5, f)
        if i < 3: arr(a, (x + 2.45, y + .5), (x + 3.55, y + .5))
a.plot([12.1, 12.1, 4.9, 4.9], [4.25, 3.3, 3.3, 2.5], color=G, lw=1.2); arr(a, (4.9, 2.5), (4.9, 2.05)); a.text(8.5, 3.4, '비슷한 조각 3개', ha='center', va='bottom', fontsize=9, color=G); save('rag')
# 2 겹쳐 자르기
a = canvas(6.4, 1.9, 12.8, 3.8); a.add_patch(Rectangle((.4, 2.7), 12, .6, fc='#eceff4')); a.text(6.4, 3, '긴 문서', ha='center', va='center', fontsize=9.5)
for i, x in enumerate([.4, 4.1, 7.8]):
    y = 1.7 - i * .6; a.add_patch(Rectangle((x, y), 4.6, .5, fc=L)); a.text(x + 2.3, y + .25, f'조각 {i + 1}', ha='center', va='center', fontsize=9)
    if i: a.add_patch(Rectangle((x, y), .9, .5, fc=R)); a.add_patch(Rectangle((x, y + .6), .9, .5, fc=R))
a.text(5.2, 1.95, '겹치는 부분', fontsize=9, color=R); save('split')
