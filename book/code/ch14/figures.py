"""14장 그림 생성: python figures.py <Pretendard ttf 폴더>"""
import glob, os, sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in glob.glob(sys.argv[1] + "/Pretendard-*.ttf"): fm.fontManager.addfont(f)
B, R, G, L = "#2a5bd7", "#d9482b", "#8a93a3", "#a9bff0"
plt.rcParams.update({"font.family": "Pretendard", "axes.unicode_minus": False, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": G, "legend.frameon": False})
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../images/ch14/')
os.makedirs(OUT, exist_ok=True)
def save(n): plt.tight_layout(); plt.savefig(OUT + n + '.svg'); plt.close()
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
def box(a, x, y, w, h, t, c=B, fs=9.5, fill='white', tc=None): a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=.08', fc=fill, ec=c, lw=1.4)); a.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=fs, color=tc or '#222')
def arr(a, p, q, c=G): a.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=11, color=c, lw=1.3, shrinkA=0, shrinkB=0))
def canvas(w, h, X, Y): f, a = plt.subplots(figsize=(w, h)); a.set_xlim(0, X); a.set_ylim(0, Y); a.axis('off'); return a
from sklearn.datasets import load_diabetes, load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
O = '#e0a526'
# 1 iris 트리
a = canvas(6.2, 2.7, 12.4, 5.4)
box(a, 3.2, 4.2, 3.6, 1, '꽃잎 너비 ≤ 0.75 ?', B, 10.5, '#e6edfc'); box(a, .4, 2.2, 2.4, 1, 'setosa', G, 10.5); box(a, 6.4, 2.2, 3.6, 1, '꽃잎 길이 ≤ 4.75 ?', B, 10.5, '#e6edfc')
box(a, 4.6, .2, 2.4, 1, 'versicolor', G, 10.5); box(a, 9.2, .2, 2.4, 1, 'virginica', G, 10.5)
for p, q, t in [((4, 4.18), (1.8, 3.22), '예'), ((6, 4.18), (8, 3.22), '아니요'), ((7.4, 2.18), (6, 1.22), '예'), ((9, 2.18), (10.4, 1.22), '아니요')]: arr(a, p, q); a.text((p[0] + q[0]) / 2 + (.15 if q[0] > p[0] else -.15), (p[1] + q[1]) / 2 + .12, t, fontsize=9, color=R, ha='left' if q[0] > p[0] else 'right')
save('tree')
# 2 나눈 땅
d = load_iris(); x, y = d.data[:, 2:], d.target; f, a = plt.subplots(figsize=(5, 3.1))
for k, (c, n) in enumerate(zip([B, R, O], d.target_names)): a.scatter(*x[y == k].T, s=16, color=c, label=n, alpha=.75)
a.axhline(.75, color='#333', lw=1.4); a.plot([4.75, 4.75], [.75, 2.6], color='#333', lw=1.4); a.set(xlabel='꽃잎 길이(cm)', ylabel='꽃잎 너비(cm)', ylim=(0, 2.6)); a.legend(loc='upper left', fontsize=9); save('regions')
# 3 깊이와 과적합
x, y = load_diabetes(return_X_y=True); s = train_test_split(x, y, train_size=.8, random_state=1); D = range(1, 16)
m = [DecisionTreeRegressor(max_depth=k, random_state=1).fit(s[0], s[2]) for k in D]
f, a = plt.subplots(figsize=(5, 2.7)); a.plot(D, [q.score(s[0], s[2]) for q in m], '-o', color=B, ms=4, label='훈련 데이터'); a.plot(D, [q.score(s[1], s[3]) for q in m], '-o', color=R, ms=4, label='평가 데이터'); a.axhline(0, color=G, lw=.8, ls=':'); a.set(xlabel='트리의 깊이', ylabel='R²'); a.legend(); save('depth')
# 4 gain 과 weight
from xgboost import XGBRegressor
x, y = load_diabetes(return_X_y=True, as_frame=True); x['noise'] = np.random.default_rng(1).normal(size=len(x)); s = train_test_split(x, y, train_size=.8, random_state=1)
b = XGBRegressor(n_estimators=100, max_depth=3, learning_rate=.1, random_state=1).fit(s[0], s[2]).get_booster()
f, ax = plt.subplots(1, 2, figsize=(6.4, 3))
for a, k, t in zip(ax, ['weight', 'gain'], ['weight: 쓰인 횟수', 'gain: 줄인 오차']):
    v = sorted(b.get_score(importance_type=k).items(), key=lambda q: q[1]); a.barh([q[0] for q in v], [q[1] for q in v], color=[R if q[0] == 'noise' else B for q in v]); a.set_title(t, fontsize=10); a.set_xticks([]); a.spines['bottom'].set_visible(False)
save('importance')
# 5 상관계수
r = np.random.default_rng(3); t = r.uniform(-1, 1, 120); f, ax = plt.subplots(1, 4, figsize=(7, 2))
for a, v in zip(ax, [t + r.normal(0, .12, 120), -t + r.normal(0, .5, 120), r.uniform(-1, 1, 120), t ** 2 + r.normal(0, .05, 120)]): a.scatter(t, v, s=7, color=B, alpha=.7); a.set_title(f'{np.corrcoef(t, v)[0, 1]:.2f}', fontsize=11); a.set_xticks([]); a.set_yticks([])
save('corr')
