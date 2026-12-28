"""28장 그림 생성: python figures.py <Pretendard ttf 폴더>"""
import glob, os, sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in glob.glob(sys.argv[1] + "/Pretendard-*.ttf"): fm.fontManager.addfont(f)
B, R, G, L = "#2a5bd7", "#d9482b", "#8a93a3", "#a9bff0"
plt.rcParams.update({"font.family": "Pretendard", "axes.unicode_minus": False, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": G, "legend.frameon": False})
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../images/ch28/')
os.makedirs(OUT, exist_ok=True)
def save(n): plt.tight_layout(); plt.savefig(OUT + n + '.svg'); plt.close()
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
def box(a, x, y, w, h, t, c=B, fs=9.5, fill='white', tc=None): a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=.08', fc=fill, ec=c, lw=1.4)); a.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=fs, color=tc or '#222')
def arr(a, p, q, c=G): a.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=11, color=c, lw=1.3, shrinkA=0, shrinkB=0))
def canvas(w, h, X, Y): f, a = plt.subplots(figsize=(w, h)); a.set_xlim(0, X); a.set_ylim(0, Y); a.axis('off'); return a

CON = [(1, 3.95, 10.1), (2, 7.55, 10.6), (4, 10.44, 15.3), (8, 9.72, 32.9)]
f, a = plt.subplots(1, 2, figsize=(6.4, 2.6))
for x, t, k in zip(a, ('캐시가 없으면', '캐시가 있으면'), (0, 1)):
    for r in range(6):
        for c in range(r + 1):
            new = c == r or not k; x.add_patch(Rectangle((c, 5 - r), .9, .9, fc=R if new else L))
    x.set_xlim(-.2, 6.1); x.set_ylim(-.2, 6.1); x.set_aspect('equal'); x.set_title(t, fontsize=10); x.axis('off')
    for r in range(6): x.text(-.35, 5.45 - r, f'{r + 1}번째', ha='right', va='center', fontsize=8)
f.text(.5, .01, '빨강: 새로 계산   파랑: 저장해 둔 값을 읽는다', ha='center', fontsize=8.5); plt.tight_layout(rect=(0, .06, 1, 1)); plt.savefig(OUT + 'kv.svg'); plt.close()

rows = {'정적 배칭': [('A', 0, 0, 8), ('B', 1, 8, 10), ('C', 2, 8, 18), ('D', 3, 18, 20), ('E', 4, 18, 21)], '연속 배칭': [('A', 0, 0, 8), ('B', 1, 1, 3), ('C', 2, 3, 13), ('D', 3, 8, 10), ('E', 4, 10, 13)]}
f, a = plt.subplots(2, 1, figsize=(6.4, 3.2), sharex=True)
for x, (t, rs) in zip(a, rows.items()):
    for i, (n, arr0, s, e) in enumerate(rs):
        x.barh(i, s - arr0, left=arr0, color='#e6e8ee', height=.7); x.barh(i, e - s, left=s, color=B, height=.7); x.text(e + .2, i, f'{e - arr0}단계', va='center', fontsize=8)
    x.set_yticks(range(5), [r[0] for r in rs]); x.invert_yaxis(); x.set_title(t, fontsize=10, loc='left')
a[1].set_xlabel('단계(회색은 기다린 시간)'); a[1].set_xlim(0, 23); save('batch')

f, a = plt.subplots(1, 2, figsize=(6.6, 2.4)); n = [str(r[0]) for r in CON]
for x, i, t, c in ((a[0], 2, '모두 합친 속도(TPS)', B), (a[1], 1, '요청 하나의 평균 지연(초)', R)):
    b = x.bar(n, [r[i] for r in CON], color=c, width=.55); x.bar_label(b, fmt='%.1f', fontsize=8.5, padding=2); x.set_title(t, fontsize=10); x.set_xlabel('동시 요청 수'); x.set_yticks([]); x.spines['left'].set_visible(False); x.margins(y=.15)
save('concurrent')

a = canvas(6.6, 2.3, 13.2, 4.6)
for y, t, ps in [(2.7, '질문을 앞에', [('질문 A', 1.6, R), ('긴 안내문', 7, R)]), (2.0, '', [('질문 B', 1.6, R), ('긴 안내문', 7, R)]), (1.0, '질문을 뒤에', [('긴 안내문', 7, R), ('질문 A', 1.6, R)]), (.3, '', [('긴 안내문', 7, L), ('질문 B', 1.6, R)])]:
    x = 2.6; a.text(2.4, y + .28, t, ha='right', va='center')
    for s, w, c in ps: a.add_patch(Rectangle((x, y), w, .55, fc=c, ec='white')); a.text(x + w / 2, y + .27, s, ha='center', va='center', fontsize=8.5, color='white' if c == R else '#222'); x += w + .05
a.text(7, 3.7, '빨강: 새로 계산   파랑: 다시 쓴다', ha='center', fontsize=8.5); save('prefix')

a = canvas(6.6, 2.4, 13.2, 4.8)
for y0, t, ov in [(2.7, '기본(eager)', 0), (.2, '겹치기(overlap)', 1)]:
    a.text(.1, y0 + 1.75, t, fontsize=9.5, weight='bold'); a.text(1.3, y0 + 1.15, 'CPU', ha='right', va='center', fontsize=8.5); a.text(1.3, y0 + .45, 'NPU', ha='right', va='center', fontsize=8.5)
    x = 1.5
    for i in range(4):
        if ov:
            if i == 0: a.add_patch(Rectangle((x, y0 + .9), .6, .5, fc=L, ec='white')); a.text(x + .3, y0 + 1.15, '1', ha='center', va='center', fontsize=8); x += .6
            if i < 3: a.add_patch(Rectangle((x, y0 + .9), .6, .5, fc=L, ec='white')); a.text(x + .3, y0 + 1.15, i + 2, ha='center', va='center', fontsize=8)
        else: a.add_patch(Rectangle((x, y0 + .9), .6, .5, fc=L, ec='white')); a.text(x + .3, y0 + 1.15, i + 1, ha='center', va='center', fontsize=8); x += .6
        a.add_patch(Rectangle((x, y0 + .2), 2, .5, fc=B, ec='white')); a.text(x + 1, y0 + .45, f'배치 {i + 1}', ha='center', va='center', fontsize=8, color='white'); x += 2
save('overlap')
