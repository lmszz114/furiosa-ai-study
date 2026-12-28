"""23장 그림 생성: python figures.py <Pretendard ttf 폴더>"""
import glob, os, sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in glob.glob(sys.argv[1] + "/Pretendard-*.ttf"): fm.fontManager.addfont(f)
B, R, G, L = "#2a5bd7", "#d9482b", "#8a93a3", "#a9bff0"
plt.rcParams.update({"font.family": "Pretendard", "axes.unicode_minus": False, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": G, "legend.frameon": False})
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../images/ch23/')
os.makedirs(OUT, exist_ok=True)
def save(n): plt.tight_layout(); plt.savefig(OUT + n + '.svg'); plt.close()
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
def box(a, x, y, w, h, t, c=B, fs=9.5, fill='white', tc=None): a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=.08', fc=fill, ec=c, lw=1.4)); a.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=fs, color=tc or '#222')
def arr(a, p, q, c=G): a.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=11, color=c, lw=1.3, shrinkA=0, shrinkB=0))
def canvas(w, h, X, Y): f, a = plt.subplots(figsize=(w, h)); a.set_xlim(0, X); a.set_ylim(0, Y); a.axis('off'); return a
def dia(a, x, y, t, c=G): a.text(x, y, t, ha='center', va='center', fontsize=9.5, bbox=dict(boxstyle='circle,pad=.35', fc='white', ec=c, lw=1.4))
# 1 상태와 노드
a = canvas(6.6, 2.5, 13.2, 5); box(a, .8, 3.4, 11.6, 1.2, '상태   text: 안녕하세요!      log: [공백을 지웠다, 느낌표를 붙였다]', G, 9.5, '#f4f6fa')
dia(a, 1.2, 1, '시작'); box(a, 3, .5, 2.4, 1, 'clean', B, 10, '#e6edfc'); box(a, 7.4, .5, 2.4, 1, 'shout', B, 10, '#e6edfc'); dia(a, 12, 1, '끝')
for p, q in [((1.8, 1), (2.95, 1)), ((5.45, 1), (7.35, 1)), ((9.85, 1), (11.4, 1))]: arr(a, p, q)
for x in (4.2, 8.6): arr(a, (x - .35, 3.35), (x - .35, 1.55), L); arr(a, (x + .35, 1.55), (x + .35, 3.35), R)
a.text(3.7, 2.45, '읽기', ha='right', va='center', fontsize=9, color=B); a.text(4.7, 2.45, '바꿀 칸만 쓰기', va='center', fontsize=9, color=R); save('state')
# 2 분기
a = canvas(6.4, 2.6, 12.8, 5.2); dia(a, .8, 2.6, '시작'); box(a, 2.2, 2.1, 2.4, 1, 'classify', R, 10, '#fbe3dc'); dia(a, 12, 2.6, '끝'); arr(a, (1.45, 2.6), (2.15, 2.6))
for y, t, k in [(4, 'greet', '인사'), (2.1, 'calculate', '계산'), (.2, 'general', '질문')]:
    box(a, 7, y, 2.6, 1, t, B, 10, '#e6edfc'); arr(a, (4.65, 2.6), (6.95, y + .5)); arr(a, (9.65, y + .5), (11.4, 2.6)); a.text(5.8, 2.6 + (y + .5 - 2.6) * .5 + .22, k, ha='center', fontsize=9, color=R, bbox=dict(fc='white', ec='none', pad=1))
save('branch')
# 3 반복
a = canvas(6.2, 1.9, 12.4, 3.8); dia(a, .9, 1.3, '시작'); box(a, 2.8, .8, 2.4, 1, 'write', R, 10, '#fbe3dc'); box(a, 7, .8, 2.4, 1, 'check', B, 10, '#e6edfc'); dia(a, 11.5, 1.3, '끝')
arr(a, (1.55, 1.3), (2.75, 1.3)); arr(a, (5.25, 1.3), (6.95, 1.3)); arr(a, (9.45, 1.3), (10.9, 1.3)); a.text(10.15, 1.45, '통과', ha='center', fontsize=9, color=G)
a.plot([8.2, 8.2, 4, 4], [1.85, 2.7, 2.7, 2.2], color=R, lw=1.3); arr(a, (4, 2.4), (4, 1.85), R); a.text(6.1, 2.8, '너무 길면 고칠 점을 들고 되돌아간다', ha='center', va='bottom', fontsize=9, color=R); save('loop')
# 4 병렬
a = canvas(6.2, 2, 12.4, 4); dia(a, .9, 2, '시작'); box(a, 7.8, 1.5, 2.2, 1, 'merge', R, 10, '#fbe3dc'); dia(a, 11.7, 2, '끝'); arr(a, (10.05, 2), (11.1, 2))
for y, t in [(2.7, 'search'), (.3, 'analyze')]: box(a, 3.2, y, 2.6, 1, t, B, 10, '#e6edfc'); arr(a, (1.55, 2), (3.15, y + .5)); arr(a, (5.85, y + .5), (7.75, 2))
save('parallel')
