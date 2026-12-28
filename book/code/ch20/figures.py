"""20장 그림 생성: python figures.py <Pretendard ttf 폴더>"""
import glob, os, sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in glob.glob(sys.argv[1] + "/Pretendard-*.ttf"): fm.fontManager.addfont(f)
B, R, G, L = "#2a5bd7", "#d9482b", "#8a93a3", "#a9bff0"
plt.rcParams.update({"font.family": "Pretendard", "axes.unicode_minus": False, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": G, "legend.frameon": False})
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../images/ch20/')
os.makedirs(OUT, exist_ok=True)
def save(n): plt.tight_layout(); plt.savefig(OUT + n + '.svg'); plt.close()
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
def box(a, x, y, w, h, t, c=B, fs=9.5, fill='white', tc=None): a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=.08', fc=fill, ec=c, lw=1.4)); a.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=fs, color=tc or '#222')
def arr(a, p, q, c=G): a.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=11, color=c, lw=1.3, shrinkA=0, shrinkB=0))
def canvas(w, h, X, Y): f, a = plt.subplots(figsize=(w, h)); a.set_xlim(0, X); a.set_ylim(0, Y); a.axis('off'); return a
# 1 다음 토큰 고르기
a = canvas(6.6, 2.3, 13.2, 4.6); box(a, .1, 1.7, 3.6, 1, '오늘은 비가 와서', B, 10, '#e6edfc'); box(a, 4.7, 1.7, 2.2, 1, '언어 모델', G, 10); arr(a, (3.75, 2.2), (4.65, 2.2)); arr(a, (6.95, 2.2), (7.8, 2.2))
for i, (t, p) in enumerate([('우산을', .55), ('집에', .25), ('길이', .12), ('바나나를', .0)]):
    y = 3.3 - i * .85; a.text(9.4, y + .25, t, ha='right', va='center', fontsize=9.5); a.add_patch(Rectangle((9.6, y), .05 + p * 5.6, .5, fc=R if i == 0 else L))
a.plot([11, 11, 1.9, 1.9], [.45, .1, .1, 1.25], color=G, lw=1.2); arr(a, (1.9, 1.2), (1.9, 1.66)); a.text(6.4, .2, '고른 토큰을 뒤에 붙이고 되풀이', ha='center', va='bottom', fontsize=9, color=G); save('next')
# 2 체인
a = canvas(6.8, 1.6, 13.6, 3.2)
for i, (t, u, c) in enumerate([('프롬프트', '빈칸을 채운다', B), ('언어 모델', '답한다', R), ('출력 파서', '글만 꺼낸다', B)]):
    x = 2.2 + i * 3.5; box(a, x, 1.4, 2.4, 1, t, c, 10, '#fbe3dc' if c == R else '#e6edfc'); a.text(x + 1.2, 1.1, u, ha='center', va='top', fontsize=9, color=G)
    arr(a, (x - 1.05, 1.9), (x - .05, 1.9))
a.text(1.05, 1.9, '사전', ha='right', va='center', fontsize=10); arr(a, (11.65, 1.9), (12.6, 1.9)); a.text(12.7, 1.9, '글', va='center', fontsize=10); save('chain')
