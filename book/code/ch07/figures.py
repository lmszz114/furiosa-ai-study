"""7장 그림 생성: python figures.py <Pretendard ttf 폴더>"""
import glob, os, sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in glob.glob(sys.argv[1] + "/Pretendard-*.ttf"): fm.fontManager.addfont(f)
B, R, G, L = "#2a5bd7", "#d9482b", "#8a93a3", "#a9bff0"
plt.rcParams.update({"font.family": "Pretendard", "axes.unicode_minus": False, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": G, "legend.frameon": False})
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../images/ch07/')
os.makedirs(OUT, exist_ok=True)
def save(n): plt.tight_layout(); plt.savefig(OUT + n + '.svg'); plt.close()

x = np.linspace(-5, 5, 400); sg = 1 / (1 + np.exp(-x))
F = {'Sigmoid': sg, 'Tanh': np.tanh(x), 'ReLU': np.maximum(0, x), 'Leaky ReLU': np.where(x > 0, x, .01 * x), 'ELU': np.where(x > 0, x, np.exp(x) - 1),
     'SELU': 1.0507 * np.where(x > 0, x, 1.6733 * (np.exp(x) - 1)), 'SiLU': x * sg, 'Mish': x * np.tanh(np.log1p(np.exp(x)))}
fig, ax = plt.subplots(2, 4, figsize=(7.2, 3.6), sharex=True)
for a, (n, v) in zip(ax.flat, F.items()):
    a.axhline(0, c=G, lw=.6); a.axvline(0, c=G, lw=.6); a.plot(x, v, c=B, lw=1.8); a.set_title(n, fontsize=10); a.set_ylim((-1.3, 1.3) if n in ('Sigmoid', 'Tanh') else (-2.2, 5)); a.tick_params(labelsize=8)
save('activations')

# 2 기울기
plt.figure(figsize=(5.4, 2.6)); plt.plot(x, sg * (1 - sg), c=R, label='Sigmoid (최대 0.25)'); plt.plot(x, 1 - np.tanh(x) ** 2, c=G, label='Tanh (최대 1)'); plt.plot(x, (x > 0) * 1., c=B, label='ReLU (0 또는 1)')
plt.xlabel('입력'); plt.ylabel('기울기'); plt.legend(fontsize=9); save('slopes')

# 3 경사하강법, 학습률별 경로
f = lambda v: v ** 2 - 4 * v + 6; fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True); t = np.linspace(-11, 15, 200)
for a, lr, s in [(ax[0], .01, '너무 작다'), (ax[1], .1, '적당하다'), (ax[2], .95, '너무 크다')]:
    p = [-10.]; [p.append(p[-1] - lr * (2 * p[-1] - 4)) for _ in range(12)]; p = np.array(p)
    a.plot(t, f(t), c=G, lw=1); a.plot(p, f(p), 'o-', c=R, ms=4, lw=1); a.scatter([2], [2], c=B, zorder=4, s=30); a.set_title(f'학습률 {lr}: {s}', fontsize=10.5); a.set_xlabel('x')
ax[0].set_ylabel('loss'); save('lr')

# 4 지역 최소와 전역 최소
g = lambda v: .05 * v ** 4 - .1 * v ** 3 - .9 * v ** 2 + 1.2 * v + 8; t = np.linspace(-4.2, 5.4, 400); plt.figure(figsize=(5.4, 2.6)); plt.plot(t, g(t), c=B)
m = [i for i in range(1, 399) if g(t[i]) < g(t[i - 1]) and g(t[i]) < g(t[i + 1])]; m.sort(key=lambda i: g(t[i])); print([(round(t[i], 2), round(g(t[i]), 2)) for i in m])
for i, n in zip(m, ['전역 최소', '지역 최소']): plt.scatter(t[i], g(t[i]), c=R, zorder=3); plt.text(t[i], g(t[i]) - 1.5, n, ha='center', color=R)
plt.ylim(-1.5, 14); plt.xticks([]); plt.yticks([]); plt.xlabel('가중치'); plt.ylabel('loss'); save('minima')

# 5 논리 게이트
fig, ax = plt.subplots(1, 3, figsize=(7, 2.5)); X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
for a, (n, y, k) in zip(ax, [('AND', [0, 0, 0, 1], 1.5), ('OR', [0, 1, 1, 1], .5), ('XOR', [0, 1, 1, 0], None)]):
    for q, c in zip(X, y): a.scatter(*q, s=110, c=B if c else 'white', edgecolors=B, zorder=3, lw=1.6)
    if k: a.plot([k - 1.3, 1.3], [1.3, k - 1.3], c=R)
    else: a.text(.5, .5, '직선 하나로\n나눌 수 없다', ha='center', va='center', color=R, fontsize=9)
    a.set_xlim(-.3, 1.3); a.set_ylim(-.3, 1.3); a.set_xticks([0, 1]); a.set_yticks([0, 1]); a.set_title(n, fontsize=10.5); a.set_aspect('equal')
save('gates')
