"""26장 그림 생성: python figures.py <Pretendard ttf 폴더>"""
import glob, os, sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in glob.glob(sys.argv[1] + "/Pretendard-*.ttf"): fm.fontManager.addfont(f)
B, R, G, L = "#2a5bd7", "#d9482b", "#8a93a3", "#a9bff0"
plt.rcParams.update({"font.family": "Pretendard", "axes.unicode_minus": False, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": G, "legend.frameon": False})
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../images/ch26/')
os.makedirs(OUT, exist_ok=True)
def save(n): plt.tight_layout(); plt.savefig(OUT + n + '.svg'); plt.close()
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
def box(a, x, y, w, h, t, c=B, fs=9.5, fill='white', tc=None): a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=.08', fc=fill, ec=c, lw=1.4)); a.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=fs, color=tc or '#222')
def arr(a, p, q, c=G): a.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=11, color=c, lw=1.3, shrinkA=0, shrinkB=0))
def canvas(w, h, X, Y): f, a = plt.subplots(figsize=(w, h)); a.set_xlim(0, X); a.set_ylim(0, Y); a.axis('off'); return a

PPL = [('F16', 8.05, 6.65, 5.8), ('Q8', 4.28, 6.64, 11.3), ('Q4', 2.50, 6.86, 11.7), ('Q2', 1.67, 12.52, 13.0)]
a = canvas(6.6, 2.3, 13.2, 4.6)
rng = np.random.default_rng(3); v = np.sort(rng.normal(0, .42, 60).clip(-1, 1))
for y, b, t in [(3.6, None, '원래 값'), (2.2, 4, '4비트'), (.8, 2, '2비트')]:
    a.plot([2, 12.4], [y, y], color='#ddd', lw=1); a.text(1.7, y, t, ha='right', va='center')
    if b is None: a.plot(7.2 + 5.1 * v, [y] * 60, '|', color=B, ms=11)
    else:
        k = 2 ** (b - 1) - 1; g = np.arange(-k, k + 1) / k; q = np.round(v * k) / k
        a.plot(7.2 + 5.1 * g, [y] * len(g), 'o', color='white', mec=G, ms=6)
        for z in g: a.plot(7.2 + 5.1 * z, y, 'o', color=R, ms=2 + 1.5 * (q == z).sum() ** .5)
        old = v if b == 4 else np.round(v * 7) / 7
        for s, e in zip(v, q): a.plot([7.2 + 5.1 * s, 7.2 + 5.1 * e], [3.35, y + .3] if b == 4 else [1.95, y + .3], color=L, lw=.4) if b == 4 else None
a.text(7.2, .1, '4비트는 자리가 15개, 2비트는 3개뿐이다', ha='center', fontsize=8.5, color='#555'); save('grid')

f, a = plt.subplots(1, 2, figsize=(6.6, 2.3), sharey=True); w = np.random.default_rng(0).normal(0, .1, 64); w[7] = 3
for x, size, t in zip(a, (64, 8), ('배율 하나를 모두 함께 쓴다', '8개마다 배율을 따로 둔다')):
    s = np.repeat(np.abs(w.reshape(-1, size)).max(1) / 7, size); q = np.round(w / s) * s
    x.plot(w, 'o', color=G, ms=3.5, label='원래 값'); x.plot(q, 'x', color=R, ms=4, label='4비트로 되돌린 값'); x.set_ylim(-.45, .6); x.set_title(t, fontsize=10); x.set_xlabel('가중치 번호')
    if size == 8: [x.axvline(i - .5, color='#ddd', lw=.6) for i in range(0, 65, 8)]
a[0].legend(fontsize=8, loc='upper right'); a[0].text(17, -.4, '7번 값 3.0은 화면 밖에 있다', fontsize=8, color='#555'); save('group')

import re
D = {r[0]: r[1:] for r in PPL}
f, a = plt.subplots(1, 3, figsize=(6.6, 2.3)); n = list(D); c = [G, B, B, R]
for x, i, t, m in zip(a, range(3), ('크기(GB)', '혼란도(낮을수록 좋다)', '만드는 속도(초당 토큰)'), ('%.1f', '%.2f', '%.1f')):
    b = x.bar(n, [D[k][i] for k in n], color=c, width=.6); x.bar_label(b, fmt=m, fontsize=8.5, padding=2); x.set_title(t, fontsize=9.5); x.set_yticks([]); x.spines['left'].set_visible(False); x.margins(y=.15); x.tick_params(labelsize=8)
save('compare')
