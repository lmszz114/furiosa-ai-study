"""27장 그림 생성: python figures.py <Pretendard ttf 폴더>"""
import glob, os, sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in glob.glob(sys.argv[1] + "/Pretendard-*.ttf"): fm.fontManager.addfont(f)
B, R, G, L = "#2a5bd7", "#d9482b", "#8a93a3", "#a9bff0"
plt.rcParams.update({"font.family": "Pretendard", "axes.unicode_minus": False, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": G, "legend.frameon": False})
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../images/ch27/')
os.makedirs(OUT, exist_ok=True)
def save(n): plt.tight_layout(); plt.savefig(OUT + n + '.svg'); plt.close()
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
def box(a, x, y, w, h, t, c=B, fs=9.5, fill='white', tc=None): a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=.08', fc=fill, ec=c, lw=1.4)); a.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=fs, color=tc or '#222')
def arr(a, p, q, c=G): a.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=11, color=c, lw=1.3, shrinkA=0, shrinkB=0))
def canvas(w, h, X, Y): f, a = plt.subplots(figsize=(w, h)); a.set_xlim(0, X); a.set_ylim(0, Y); a.axis('off'); return a

INP = [(41, .63), (239, 2.07), (459, 4.22), (899, 8.37)]
OUTP = [(20, 2.26), (40, 4.01), (80, 7.35), (160, 14.99)]
a = canvas(6.6, 2.1, 13.2, 4.2)
a.add_patch(Rectangle((1, 1.6), 3.2, 1.2, fc=L, ec='white')); a.text(2.6, 2.2, '프리필\n질문을 읽는다', ha='center', va='center', fontsize=9)
for i in range(14): a.add_patch(Rectangle((4.25 + i * .56, 1.6), .5, 1.2, fc=B, ec='white'))
a.text(8.1, 3.1, '디코드: 토큰을 하나씩 만든다', ha='center', fontsize=9)
for x, t in [(1, '요청'), (4.75, '첫 토큰'), (12.05, '끝')]: a.plot([x, x], [1.2, 3], color=G, lw=1, ls=':'); a.text(x, 3.45 if x != 4.75 else 3.45, t, ha='center', fontsize=9, color=R)
for p, q, y, t in [(1, 4.75, .95, 'TTFT'), (1, 12.05, .3, '지연 시간')]:
    a.annotate('', (q, y), (p, y), arrowprops=dict(arrowstyle='<|-|>', color=G)); a.text((p + q) / 2, y + .12, t, ha='center', fontsize=9)
save('timeline')
f, a = plt.subplots(1, 2, figsize=(6.6, 2.4))
a[0].plot(*zip(*INP), 'o-', color=R); a[0].set_xlabel('입력 토큰'); a[0].set_ylabel('첫 토큰까지(초)'); a[0].set_title('입력이 길면 시작이 늦다', fontsize=10)
a[1].plot(*zip(*OUTP), 'o-', color=B); a[1].set_xlabel('출력 토큰'); a[1].set_ylabel('전체 시간(초)'); a[1].set_title('출력이 길면 끝이 늦다', fontsize=10)
for x in a: x.set_xlim(0); x.set_ylim(0)
save('lengths')
