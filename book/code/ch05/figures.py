"""5장 그림 생성: python figures.py <Pretendard ttf 폴더>"""
import glob, os, sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in glob.glob(sys.argv[1] + "/Pretendard-*.ttf"): fm.fontManager.addfont(f)
B, R, G, L = "#2a5bd7", "#d9482b", "#8a93a3", "#a9bff0"
plt.rcParams.update({"font.family": "Pretendard", "axes.unicode_minus": False, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": G, "legend.frameon": False})
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../images/ch05/')
os.makedirs(OUT, exist_ok=True)
def save(n): plt.tight_layout(); plt.savefig(OUT + n + '.svg'); plt.close()

# 1 시그모이드
z = np.linspace(-8, 8, 200); plt.figure(figsize=(5.4, 2.7)); plt.plot(z, 1 / (1 + np.exp(-z)), c=B, lw=2)
plt.axhline(.5, c=G, ls='--', lw=1); plt.scatter([0], [.5], c=R, zorder=3); plt.text(.4, .42, '0을 넣으면 0.5', color=R, fontsize=9)
plt.text(-7.8, .54, '0.5 이상이면 1로 판정', fontsize=9, color='#555'); plt.xlabel('입력'); plt.ylabel('출력'); save('sigmoid')

# 2 로그 손실
p = np.linspace(.005, .995, 300); plt.figure(figsize=(5.4, 2.7)); plt.plot(p, -np.log(p), c=B, label='정답이 1일 때'); plt.plot(p, -np.log(1 - p), c=R, label='정답이 0일 때')
plt.xlabel('모델이 1이라고 예측한 확률'); plt.ylabel('loss'); plt.legend(loc='upper center'); save('bce')

# 3 혼동 행렬 (ex02 결과)
c = np.array([[60, 4], [5, 102]]); fig, ax = plt.subplots(figsize=(3.9, 2.9))
for i in range(2):
    for j in range(2):
        ax.add_patch(plt.Rectangle((j, 1 - i), .96, .96, color=B if i == j else '#f3c2b7'))
        ax.text(j + .48, 1.48 - i, f'{c[i, j]}\n' + ('맞힘' if i == j else '틀림'), ha='center', va='center', color='white' if i == j else '#7a2a18', fontsize=12)
ax.set_xlim(0, 2); ax.set_ylim(0, 2); ax.set_xticks([.48, 1.48], ['예측 0 (악성)', '예측 1 (양성)']); ax.set_yticks([1.48, .48], ['정답 0', '정답 1'])
ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]; save('confusion')

# 4 손글씨 숫자
from sklearn.datasets import load_digits
d = load_digits(); fig, ax = plt.subplots(1, 10, figsize=(7, 1.1))
for i, a in enumerate(ax): a.imshow(d.images[i], cmap='gray_r', interpolation='nearest'); a.axis('off'); a.set_title(d.target[i], fontsize=10)
save('digits')
