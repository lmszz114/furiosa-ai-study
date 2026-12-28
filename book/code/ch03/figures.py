"""3장 그림 생성: python figures.py <Pretendard ttf 폴더> (data 폴더가 있는 위치에서 실행)"""
import glob, os, sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in glob.glob(sys.argv[1] + "/Pretendard-*.ttf"): fm.fontManager.addfont(f)
B, R, G, L = "#2a5bd7", "#d9482b", "#8a93a3", "#a9bff0"
plt.rcParams.update({"font.family": "Pretendard", "axes.unicode_minus": False, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": G, "legend.frameon": False})
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../images/ch03/')
os.makedirs(OUT, exist_ok=True)
def save(n): plt.tight_layout(); plt.savefig(OUT + n + '.svg'); plt.close()

import pandas as pd

# 1 시간대별 평균 대여량 (따릉이, 훈련 데이터)
d = pd.read_csv('./data/ddarung/train.csv', index_col=0).groupby('hour')['count'].mean()
print(d.round(0).to_dict())
plt.figure(figsize=(5.8, 2.7)); plt.bar(d.index, d.values, color=[R if h in (8, 18) else L for h in d.index])
for h in (8, 18): plt.text(h, d[h] + 4, f'{d[h]:.0f}', ha='center', color=R)
plt.xlabel('시각(시)'); plt.ylabel('평균 대여량'); plt.xticks(range(0, 24, 3)); save('hour')

# 2 채우는 방법 비교 (ex03의 x3, ex04의 시계열)
raw = np.array([np.nan, 2, np.nan, np.nan, 8, 10, 14, np.nan]); s = pd.Series(raw); t = np.arange(8)
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
for a, (n, v) in zip(ax, [('평균', s.fillna(s.mean())), ('ffill', s.ffill()), ('보간', s.interpolate())]):
    m = s.isna() & v.notna()
    a.plot(t, v, c=G, lw=1); a.scatter(t[~s.isna()], s.dropna(), c=B, s=26, zorder=3, label='원래 값')
    a.scatter(t[m], v[m], c=R, s=34, marker='^', zorder=3, label='채운 값'); a.set_title(n, fontsize=10.5); a.set_xlabel('날짜 순서')
ax[2].legend(loc='upper left', fontsize=8.5); save('fill')
