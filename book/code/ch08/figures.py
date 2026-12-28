"""8장 그림 생성: python figures.py <Pretendard ttf 폴더>"""
import glob, os, sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in glob.glob(sys.argv[1] + "/Pretendard-*.ttf"): fm.fontManager.addfont(f)
B, R, G, L = "#2a5bd7", "#d9482b", "#8a93a3", "#a9bff0"
plt.rcParams.update({"font.family": "Pretendard", "axes.unicode_minus": False, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": G, "legend.frameon": False})
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../images/ch08/')
os.makedirs(OUT, exist_ok=True)
def save(n): plt.tight_layout(); plt.savefig(OUT + n + '.svg'); plt.close()
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
def box(a, x, y, w, h, t, c=B, fs=9.5, fill='white', tc=None): a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=.08', fc=fill, ec=c, lw=1.4)); a.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=fs, color=tc or '#222')
def arr(a, p, q, c=G): a.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=11, color=c, lw=1.3, shrinkA=0, shrinkB=0))
def canvas(w, h, X, Y): f, a = plt.subplots(figsize=(w, h)); a.set_xlim(0, X); a.set_ylim(0, Y); a.axis('off'); return a
from tensorflow.keras.datasets import mnist
im = mnist.load_data()[0][0][0]

# 1 이미지는 숫자표
fig, ax = plt.subplots(1, 2, figsize=(6.8, 3.1)); ax[0].imshow(im, cmap='gray'); ax[0].add_patch(Rectangle((10.5, 4.5), 8, 8, fill=False, ec=R, lw=1.8)); ax[0].set_title('28 × 28 픽셀', fontsize=10)
p = im[5:13, 11:19]; ax[1].imshow(p, cmap='gray'); ax[1].set_title('빨간 네모 안의 값', fontsize=10)
for i in range(8):
    for j in range(8): ax[1].text(j, i, p[i, j], ha='center', va='center', fontsize=8, color='black' if p[i, j] > 120 else 'white')
for a in ax: a.axis('off')
save('pixels')

# 2 합성곱
a = canvas(6.8, 2.6, 13.6, 5.2); x = [[0, 0, 0, 0], [0, 1, 2, 0], [0, 2, 3, 0], [0, 0, 0, 0]]; o = [[1, 3, 2], [3, 8, 5], [2, 5, 3]]
def grid(v, x0, y0, hot=(), c=B):
    for i, r in enumerate(v):
        for j, n in enumerate(r): a.add_patch(Rectangle((x0 + j, y0 - i), 1, 1, fc='#fbe3dc' if (i, j) in hot else 'white', ec=c, lw=1)); a.text(x0 + j + .5, y0 - i + .5, n, ha='center', va='center', fontsize=10.5)
grid(x, .2, 3.6, {(1, 1), (1, 2), (2, 1), (2, 2)}); grid([[1, 1], [1, 1]], 5.9, 2.6, c=R); grid(o, 10, 3.1, {(1, 1)})
a.text(5, 2.55, '×', fontsize=16, ha='center', va='center'); a.text(8.95, 2.55, '=', fontsize=16, ha='center', va='center')
for t, q in [('입력 4×4', 2.2), ('커널 2×2', 6.9), ('출력 3×3', 11.5)]: a.text(q, 4.85, t, ha='center', fontsize=10)
a.text(6.8, .1, '색칠한 자리: 1×1 + 2×1 + 2×1 + 3×1 = 8', ha='center', color=R, fontsize=10); save('conv')

# 3 경계 찾기
k = np.array([[-1, 0, 1]] * 3); cv = lambda x, k: np.array([[np.sum(x[i:i + 3, j:j + 3] * k) for j in range(26)] for i in range(26)])
fig, ax = plt.subplots(1, 3, figsize=(6.8, 2.5))
for q, v, t in zip(ax, [im, cv(im / 255., k), cv(im / 255., k.T)], ['원본', '세로 경계를 찾는 커널', '가로 경계를 찾는 커널']): q.imshow(v, cmap='gray'); q.set_title(t, fontsize=10); q.axis('off')
save('edges')

# 4 맥스 풀링
a = canvas(5.6, 2.3, 11.2, 4.6); C4 = ['#e6edfc', '#fbe3dc', '#e4f1e6', '#f3ecd6']; v = [[1, 3, 2, 0], [4, 2, 1, 1], [0, 1, 5, 6], [2, 1, 7, 8]]
for i in range(4):
    for j in range(4): a.add_patch(Rectangle((.3 + j, 3.3 - i), 1, 1, fc=C4[i // 2 * 2 + j // 2], ec=G)); m = v[i][j]; big = m == max(v[p][q] for p in range(i // 2 * 2, i // 2 * 2 + 2) for q in range(j // 2 * 2, j // 2 * 2 + 2)); a.text(.8 + j, 3.8 - i, m, ha='center', va='center', fontsize=11, weight='bold' if big else 'normal')
arr(a, (4.9, 2.3), (7.3, 2.3)); a.text(6.1, 2.55, '칸마다 최댓값', ha='center', fontsize=9.5)
for i, r in enumerate([[4, 2], [2, 8]]):
    for j, m in enumerate(r): a.add_patch(Rectangle((7.9 + j, 2.3 - i), 1, 1, fc=C4[i * 2 + j], ec=G)); a.text(8.4 + j, 2.8 - i, m, ha='center', va='center', fontsize=11, weight='bold')
save('pool')

# 5 CNN 전체 구조
a = canvas(7.2, 2, 21.6, 6); xs = [(.2, 1.9, 3.6, '입력\n28×28×1'), (3.3, 2.3, 3.2, 'Conv2D\n26×26×32'), (6.8, 2.3, 2.2, 'Pooling\n13×13×32'), (10.3, 2.3, 1.9, 'Conv2D\n11×11×64'), (13.8, 2.3, 1.5, 'Pooling\n5×5×64'), (17.3, 1.5, 4.4, 'Flatten\n1600'), (19.9, 1.5, 2.4, 'Dense\n10')]
for i, (x0, w, h, t) in enumerate(xs):
    a.add_patch(Rectangle((x0, 3.5 - h / 2), w, h, fc='#e6edfc' if i < 5 else '#fbe3dc', ec=B if i < 5 else R, lw=1.2)); a.text(x0 + w / 2, .1, t, ha='center', fontsize=8.5)
    if i: arr(a, (xs[i - 1][0] + xs[i - 1][1] + .1, 3.5), (x0 - .1, 3.5))
save('cnn')
