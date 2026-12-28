"""11장 그림 생성: python figures.py <Pretendard ttf 폴더>"""
import glob, os, sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in glob.glob(sys.argv[1] + "/Pretendard-*.ttf"): fm.fontManager.addfont(f)
B, R, G, L = "#2a5bd7", "#d9482b", "#8a93a3", "#a9bff0"
plt.rcParams.update({"font.family": "Pretendard", "axes.unicode_minus": False, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": G, "legend.frameon": False})
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../images/ch11/')
os.makedirs(OUT, exist_ok=True)
def save(n): plt.tight_layout(); plt.savefig(OUT + n + '.svg'); plt.close()
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
def box(a, x, y, w, h, t, c=B, fs=9.5, fill='white', tc=None): a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=.08', fc=fill, ec=c, lw=1.4)); a.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=fs, color=tc or '#222')
def arr(a, p, q, c=G): a.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=11, color=c, lw=1.3, shrinkA=0, shrinkB=0))
def canvas(w, h, X, Y): f, a = plt.subplots(figsize=(w, h)); a.set_xlim(0, X); a.set_ylim(0, Y); a.axis('off'); return a
# 1 순환 구조
a = canvas(6.6, 2.4, 13.2, 4.8)
for i, (u, v) in enumerate([('8', '1번째 시점'), ('9', '2번째 시점'), ('10', '3번째 시점')]):
    x = .8 + i * 3.8; box(a, x, 1.7, 2.2, 1.1, 'RNN', B, 10.5, '#e6edfc'); box(a, x + .6, .1, 1, .8, u, G); arr(a, (x + 1.1, .92), (x + 1.1, 1.68)); a.text(x + 1.3, 1.25, v, fontsize=8.5, color=G)
    if i < 2: arr(a, (x + 2.22, 2.25), (x + 3.78, 2.25), R); a.text(x + 3, 2.42, '기억', ha='center', fontsize=9, color=R)
arr(a, (9.5, 2.82), (9.5, 3.7)); box(a, 8.6, 3.72, 1.8, .9, '다음 값', R, 9.5); save('rnn')

# 2 창 밀기
a = canvas(5.8, 2.5, 11.6, 5.3)
for i in range(4):
    y = 4.2 - i * 1.15
    for n in range(1, 9):
        c = '#e6edfc' if i < n <= i + 4 else '#fbe3dc' if n == i + 5 else 'white'; a.add_patch(Rectangle((.3 + n, y), 1, .85, fc=c, ec=G, lw=.8)); a.text(.8 + n, y + .42, n, ha='center', va='center', fontsize=10, color='#222' if i < n <= i + 5 else '#bbb')
    a.text(1.1, y + .42, f'창 {i}', ha='right', va='center', fontsize=9.5)
a.text(10, 4.6, '입력 4개', color=B, fontsize=9.5); a.text(10, 3.45, '정답 1개', color=R, fontsize=9.5); save('window')
if os.path.exists('./save/jena_plot.npz'):
    d = np.load('./save/jena_plot.npz'); s = slice(1000, 1000 + 24 * 8); plt.figure(figsize=(6.6, 2.7)); h = np.arange(24 * 8) / 24
    plt.plot(h, d['y'][s], c='#222', lw=1.5, label='실제 온도'); plt.plot(h, d['p'][s], c=R, lw=1.4, label='12시간 전에 예보한 값'); plt.plot(h, d['now'][s], c=L, lw=1.1, label='12시간 전 온도'); plt.xlabel('날짜(일)'); plt.ylabel('온도(°C)'); plt.legend(fontsize=8.5, ncol=3, loc='upper center', bbox_to_anchor=(.5, 1.2)); save('jena')
