"""18장 그림 생성: python figures.py <Pretendard ttf 폴더>"""
import glob, os, sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in glob.glob(sys.argv[1] + "/Pretendard-*.ttf"): fm.fontManager.addfont(f)
B, R, G, L = "#2a5bd7", "#d9482b", "#8a93a3", "#a9bff0"
plt.rcParams.update({"font.family": "Pretendard", "axes.unicode_minus": False, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": G, "legend.frameon": False})
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../images/ch18/')
os.makedirs(OUT, exist_ok=True)
def save(n): plt.tight_layout(); plt.savefig(OUT + n + '.svg'); plt.close()
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
def box(a, x, y, w, h, t, c=B, fs=9.5, fill='white', tc=None): a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=.08', fc=fill, ec=c, lw=1.4)); a.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=fs, color=tc or '#222')
def arr(a, p, q, c=G): a.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=11, color=c, lw=1.3, shrinkA=0, shrinkB=0))
def canvas(w, h, X, Y): f, a = plt.subplots(figsize=(w, h)); a.set_xlim(0, X); a.set_ylim(0, Y); a.axis('off'); return a
# 1 미니배치
a = canvas(6.4, 2, 12.8, 4); r = np.random.default_rng(3).permutation(12); C = ['#e6edfc', '#fbe3dc', '#fdf1d6']
for i in range(12): a.add_patch(Rectangle((2.4 + i * .8, 2.6), .75, .75, fc='white', ec=G)); a.text(2.775 + i * .8, 2.97, i, ha='center', va='center', fontsize=9.5)
for i in range(12): a.add_patch(Rectangle((2.4 + i * .8 + (i // 4) * .15, .6), .75, .75, fc=C[i // 4], ec=G)); a.text(2.775 + i * .8 + (i // 4) * .15, .97, r[i], ha='center', va='center', fontsize=9.5)
a.text(.1, 2.97, '원래 순서', va='center', fontsize=10); a.text(.1, .97, '섞은 순서', va='center', fontsize=10); arr(a, (7.2, 2.5), (7.2, 1.45), R); a.text(7.4, 1.95, 'randperm', va='center', fontsize=9.5, color=R)
for k in range(3): a.text(4 + k * 3.35, .1, f'배치 {k + 1}', ha='center', fontsize=9.5, color=G)
save('minibatch')
# 2 기울기 소실
import torch
z = torch.linspace(-5, 25, 200); f, ax = plt.subplots(figsize=(5, 2.6)); g = []
for F in (lambda t: torch.nn.functional.binary_cross_entropy(torch.sigmoid(t), torch.zeros_like(t), reduction='sum'), lambda t: torch.nn.functional.binary_cross_entropy_with_logits(t, torch.zeros_like(t), reduction='sum')): t = z.clone().requires_grad_(True); F(t).backward(); g.append(t.grad.numpy())
ax.plot(z, g[1], color=B, lw=2.4, label='BCEWithLogitsLoss'); ax.plot(z, g[0], color=R, lw=1.6, ls='--', label='Sigmoid + BCELoss'); ax.set(xlabel='모델의 출력(정답은 0)', ylabel='기울기', ylim=(-.05, 1.2)); ax.legend(fontsize=9, loc='center'); save('logit')
# 3 지름길
a = canvas(6.4, 1.9, 12.8, 3.8); box(a, .1, 1, 1.1, 1, 'x', G, 11); box(a, 2, 1, 2.2, 1, 'linear1\n+ relu', B, 9.5, '#e6edfc'); box(a, 5.4, 1, 2.2, 1, 'linear2\n+ relu', B, 9.5, '#e6edfc'); box(a, 8.4, 1.05, .9, .9, '+', R, 13); box(a, 10.2, 1, 2.2, 1, 'linear3', B, 9.5, '#e6edfc')
for p, q in [(1.22, 1.98), (4.22, 5.38), (7.62, 8.38), (9.32, 10.18)]: arr(a, (p, 1.5), (q, 1.5))
a.plot([4.8, 4.8, 8.85], [1.5, 3, 3], color=R, lw=1.4); arr(a, (8.85, 3.02), (8.85, 1.97), R); a.text(6.8, 3.12, '지름길', ha='center', fontsize=9.5, color=R); save('shortcut')
