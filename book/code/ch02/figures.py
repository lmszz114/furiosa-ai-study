"""2장 그림 생성: python figures.py <Pretendard ttf 폴더>"""
import glob, sys, os
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error as mse, r2_score
from sklearn.model_selection import train_test_split
for f in glob.glob(sys.argv[1] + '/Pretendard-*.ttf'): fm.fontManager.addfont(f)
B, R, G = '#2a5bd7', '#d9482b', '#8a93a3'
plt.rcParams.update({'font.family': 'Pretendard', 'axes.unicode_minus': False, 'font.size': 10,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': G, 'legend.frameon': False})
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../images/ch02/')
def save(n): plt.tight_layout(); plt.savefig(OUT + n + '.svg'); plt.close()

# 1 순차 분리와 무작위 분리
x = np.linspace(0, 10, 40); y = 0.3 * x**2 + np.random.default_rng(0).normal(0, 1.2, 40)
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3), sharey=True)
i = np.arange(40); a, b = train_test_split(i, train_size=0.7, random_state=1004)
for k, (t, tr, te) in enumerate([('앞에서부터 순서대로', i[:28], i[28:]), ('무작위로 섞어서', a, b)]):
    m = LinearRegression().fit(x[tr, None], y[tr]); e = mse(y[te], m.predict(x[te, None]))
    print(t, 'test MSE', round(e, 2), 'train MSE', round(mse(y[tr], m.predict(x[tr, None])), 2))
    ax[k].scatter(x[tr], y[tr], c=B, s=18, label='train'); ax[k].scatter(x[te], y[te], c=R, s=24, marker='^', label='test')
    ax[k].plot(x, m.predict(x[:, None]), c='#333', lw=1.3); ax[k].set_title(f'{t} (test MSE {e:.1f})', fontsize=10.5); ax[k].set_xlabel('x')
ax[0].set_ylabel('y'); ax[0].legend(); save('split')

# 2 점과 예측선 (ex03 데이터, 최소제곱 직선)
x = np.arange(1, 21); y = np.array([1,2,4,3,5,7,9,3,8,12,13,8,14,15,16,9,6,17,23,20])
p = LinearRegression().fit(x[:, None], y).predict(x[:, None]); print('직선 최소 MSE', round(mse(y, p), 2))
plt.figure(figsize=(5.4, 3)); plt.vlines(x, y, p, color=G, lw=1, alpha=.7)
plt.scatter(x, y, c=B, s=26, zorder=3, label='실제값'); plt.plot(x, p, c=R, label='예측선')
plt.xlabel('x'); plt.ylabel('y'); plt.xticks(range(0, 21, 5)); plt.legend(); save('scatter')

# 3 오차와 제곱 오차
plt.figure(figsize=(5.4, 2.8)); e = np.linspace(-10, 10, 200)
plt.plot(e, e**2, c=R, label='제곱 오차'); plt.plot(e, abs(e), c=B, label='오차의 절댓값')
plt.xlabel('오차 (실제값 - 예측값)'); plt.ylabel('벌점'); plt.legend(); save('square')

# 4 분리 시드에 따른 R2
X, Y = load_diabetes(return_X_y=True); s = []
for r in range(200):
    a, b, c, d = train_test_split(X, Y, train_size=0.75, random_state=r); s.append(r2_score(d, LinearRegression().fit(a, c).predict(b)))
print('시드 200개 R2 min/mean/max', *(round(float(v), 3) for v in (min(s), np.mean(s), max(s))))
plt.figure(figsize=(5.4, 2.8)); plt.hist(s, bins=22, color='#a9bff0', edgecolor='white'); plt.axvline(np.mean(s), c=R, lw=2, label=f'평균 {np.mean(s):.2f}')
plt.xlabel('test R²'); plt.ylabel('횟수'); plt.legend(); save('seeds')
