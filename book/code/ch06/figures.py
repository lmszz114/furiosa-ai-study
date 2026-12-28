"""6장 그림 생성: python figures.py <Pretendard ttf 폴더>"""
import glob, os, sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in glob.glob(sys.argv[1] + "/Pretendard-*.ttf"): fm.fontManager.addfont(f)
B, R, G, L = "#2a5bd7", "#d9482b", "#8a93a3", "#a9bff0"
plt.rcParams.update({"font.family": "Pretendard", "axes.unicode_minus": False, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": G, "legend.frameon": False})
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../images/ch06/')
os.makedirs(OUT, exist_ok=True)
def save(n): plt.tight_layout(); plt.savefig(OUT + n + '.svg'); plt.close()

from sklearn.datasets import load_wine
# 1 와인 데이터 열별 범위
w = load_wine(); X = w.data; names = ['알코올', '말산', '회분', '회분 알칼리도', '마그네슘', '총 페놀', '플라보노이드', '비플라보노이드', '프로안토시아닌', '색 농도', '색조', 'OD280/315', '프롤린']
print(X.min(0).round(2), X.max(0).round(2)); print(w.feature_names)
plt.figure(figsize=(6, 3.4)); plt.barh(names[::-1], X.max(0)[::-1], color=[R if n in ('프롤린', '마그네슘') else L for n in names[::-1]])
for i, v in enumerate(X.max(0)[::-1]): plt.text(v + 15, i, f'{v:g}', va='center', fontsize=8.5)
plt.xlabel('열의 최댓값'); save('wine')

# 2 분할 전 fit과 분할 후 fit
fig, ax = plt.subplots(figsize=(5.8, 1.9))
for yy, tr, te, t in [(1, (0, 1), (-.06, 1.12), '훈련 데이터로 fit')]:
    ax.barh(1, 1, left=0, color=B, height=.45); ax.barh(0, 1.18, left=-.06, color=R, height=.45, alpha=.75)
ax.axvline(0, c=G, ls='--', lw=1); ax.axvline(1, c=G, ls='--', lw=1); ax.set_yticks([1, 0], ['x_train', 'x_test']); ax.set_xticks([0, 1]); ax.set_xlim(-.25, 1.3)
ax.text(.5, 1, '정확히 0~1', ha='center', va='center', color='white'); ax.text(.53, 0, '0보다 작거나 1보다 클 수 있다', ha='center', va='center', color='white'); save('range')

# 3 이상치와 스케일러 (ex02)
from sklearn.preprocessing import MinMaxScaler, RobustScaler
x = np.array([1, 2, 3, 4, 100.]).reshape(-1, 1); fig, ax = plt.subplots(2, 1, figsize=(6, 2.3))
for a, s, t in [(ax[0], MinMaxScaler(), 'MinMaxScaler: 1, 2, 3, 4가 한곳에 뭉친다'), (ax[1], RobustScaler(), 'RobustScaler: 1, 2, 3, 4의 간격이 살아 있다')]:
    v = s.fit_transform(x).ravel(); a.axhline(0, c=G, lw=.8); a.scatter(v[:4], [0] * 4, c=B, s=40, zorder=3); a.set_yticks([]); a.set_title(t, fontsize=10, loc='left'); a.spines['left'].set_visible(False); a.spines['bottom'].set_visible(False)
    if v[4] < 2: a.scatter(v[4], 0, c=R, s=40, zorder=3)
    else: a.text(1.0, .02, f'이상치는 화면 밖 {v[4]:.1f} →', color=R, ha='right', va='bottom', fontsize=9)
    a.set_xlim(-1.1, 1.1)
save('outlier')

# 4 층별 파라미터 (ex04)
ns = [1, 3, 4, 3, 1]; p = {(i, j): (i * 1.6, j - (n - 1) / 2) for i, n in enumerate(ns) for j in range(n)}; plt.figure(figsize=(6.2, 2.9))
for (i, j), q in p.items():
    for (u, v), r in p.items():
        if u == i + 1: plt.plot([q[0], r[0]], [q[1], r[1]], c=L, lw=1, zorder=1)
for (i, j), q in p.items(): plt.scatter(*q, s=190, c=G if i == 0 else B, zorder=2)
for i, t in enumerate(['1×3+3 = 6', '3×4+4 = 16', '4×3+3 = 15', '3×1+1 = 4']): plt.text(1.6 * i + .8, -2.2, t, ha='center', fontsize=10, color=R)
plt.ylim(-2.5, 1.9); plt.axis('off'); save('params')
