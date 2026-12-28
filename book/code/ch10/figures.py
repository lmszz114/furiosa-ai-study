"""10장 그림 생성: python figures.py <Pretendard ttf 폴더>"""
import glob, os, sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in glob.glob(sys.argv[1] + "/Pretendard-*.ttf"): fm.fontManager.addfont(f)
B, R, G, L = "#2a5bd7", "#d9482b", "#8a93a3", "#a9bff0"
plt.rcParams.update({"font.family": "Pretendard", "axes.unicode_minus": False, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": G, "legend.frameon": False})
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../images/ch10/')
os.makedirs(OUT, exist_ok=True)
def save(n): plt.tight_layout(); plt.savefig(OUT + n + '.svg'); plt.close()
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
def box(a, x, y, w, h, t, c=B, fs=9.5, fill='white', tc=None): a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=.08', fc=fill, ec=c, lw=1.4)); a.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=fs, color=tc or '#222')
def arr(a, p, q, c=G): a.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=11, color=c, lw=1.3, shrinkA=0, shrinkB=0))
def canvas(w, h, X, Y): f, a = plt.subplots(figsize=(w, h)); a.set_xlim(0, X); a.set_ylim(0, Y); a.axis('off'); return a
# 1 전이학습의 세 단계
a = canvas(7, 2.9, 14, 5.8)
for k, (t, f, h, s) in enumerate([('① 원래 모델', '사진 100만 장으로\n훈련한 특징 추출기', '1000종 분류기', '이미지넷'), ('② 분류기 교체', '특징 추출기\n(동결)', '새 분류기\n(훈련)', '학습률 0.001'), ('③ 미세 조정', '앞쪽 (동결)\n뒤쪽 (훈련)', '분류기\n(훈련)', '학습률 0.00001')]):
    x = .2 + k * 4.7; a.text(x + 2, 5.35, t, ha='center', fontsize=10.5); a.text(x + 2, .1, s, ha='center', fontsize=9.5, color=G)
    if k < 2: box(a, x, .8, 4, 2.6, f, G if k else B, 9.5, '#eef0f4' if k else '#e6edfc')
    else: box(a, x, .8, 4, 1.25, '앞쪽 층 (동결)', G, 9.5, '#eef0f4'); box(a, x, 2.15, 4, 1.25, '뒤쪽 층 (훈련)', R, 9.5, '#fbe3dc')
    box(a, x, 3.8, 4, 1.15, h, B if k == 0 else R, 9.5, '#e6edfc' if k == 0 else '#fbe3dc'); arr(a, (x + 2, 3.42), (x + 2, 3.78))
save('steps')
