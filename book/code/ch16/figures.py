"""16장 그림 생성: python figures.py <Pretendard ttf 폴더>"""
import glob, os, sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in glob.glob(sys.argv[1] + "/Pretendard-*.ttf"): fm.fontManager.addfont(f)
B, R, G, L = "#2a5bd7", "#d9482b", "#8a93a3", "#a9bff0"
plt.rcParams.update({"font.family": "Pretendard", "axes.unicode_minus": False, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": G, "legend.frameon": False})
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../images/ch16/')
os.makedirs(OUT, exist_ok=True)
def save(n): plt.tight_layout(); plt.savefig(OUT + n + '.svg'); plt.close()
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
def box(a, x, y, w, h, t, c=B, fs=9.5, fill='white', tc=None): a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=.08', fc=fill, ec=c, lw=1.4)); a.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=fs, color=tc or '#222')
def arr(a, p, q, c=G): a.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=11, color=c, lw=1.3, shrinkA=0, shrinkB=0))
def canvas(w, h, X, Y): f, a = plt.subplots(figsize=(w, h)); a.set_xlim(0, X); a.set_ylim(0, Y); a.axis('off'); return a
# 1 배깅과 부스팅
a = canvas(6.8, 3.4, 13.6, 6.8); a.text(3, 6.4, '배깅: 따로 배우고 평균', ha='center', fontsize=10.5, color=B, weight='bold'); a.text(10.3, 6.4, '부스팅: 차례로 고친다', ha='center', fontsize=10.5, color=R, weight='bold')
box(a, 1.9, 5, 2.2, .8, '데이터', G, 10)
for i in range(3): x = .1 + i * 2; arr(a, (3, 4.98), (x + .8, 4.12)); box(a, x, 3.3, 1.7, .8, f'표본 {i + 1}', G, 9.5); arr(a, (x + .85, 3.28), (x + .85, 2.72)); box(a, x, 1.9, 1.7, .8, f'트리 {i + 1}', B, 9.5, '#e6edfc'); arr(a, (x + .85, 1.88), (3, 1.02))
box(a, 1.9, .2, 2.2, .8, '평균', B, 10)
for i in range(3):
    y = 4.9 - i * 1.55; box(a, 7.4, y, 2.6, .9, ['데이터', '남은 오차', '남은 오차'][i], G, 9.5); arr(a, (10.02, y + .45), (10.75, y + .45)); box(a, 10.8, y, 2.2, .9, f'트리 {i + 1}', R, 9.5, '#fbe3dc')
    if i < 2: arr(a, (11.2, y - .02), (9.4, y - .62), R)
arr(a, (11.9, 1.78), (11.9, 1.12)); box(a, 10.3, .2, 3.2, .88, '모두 더한다', R, 10); save('families')
# 2 부스팅이 곡선을 따라가는 모습
from sklearn.ensemble import GradientBoostingRegressor
r = np.random.default_rng(1); x = np.sort(r.uniform(0, 6, 90)); y = np.sin(x) + r.normal(0, .18, 90); g = np.linspace(0, 6, 400); f, ax = plt.subplots(1, 3, figsize=(6.9, 2.2), sharey=True)
for a, n in zip(ax, [1, 5, 40]): a.scatter(x, y, s=8, color=L); a.plot(g, GradientBoostingRegressor(n_estimators=n, learning_rate=.3, max_depth=2, random_state=1).fit(x[:, None], y).predict(g[:, None]), color=R, lw=1.8); a.set_title(f'{n}그루', fontsize=10); a.set_xticks([]); a.set_yticks([])
save('boosting')
# 3 스태킹
a = canvas(6.4, 2.4, 12.8, 4.8); box(a, .1, 1.9, 2, 1, '데이터', G, 10)
for i, t in enumerate(['트리', '랜덤 포레스트', '선형 회귀']): y = 3.6 - i * 1.7; arr(a, (2.12, 2.4), (3.0, y + .5)); box(a, 3.05, y, 2.6, 1, t, B, 10, '#e6edfc'); arr(a, (5.67, y + .5), (6.5, 2.4))
box(a, 6.55, 1.6, 2.3, 1.6, '예측 세 개가\n새 입력이 된다', G, 9.5); arr(a, (8.87, 2.4), (9.45, 2.4)); box(a, 9.5, 1.9, 1.7, 1, '메타 모델', R, 10, '#fbe3dc'); arr(a, (11.22, 2.4), (11.7, 2.4)); a.text(11.8, 2.4, '답', va='center', fontsize=11); save('stacking')
