"""22장 그림 생성: python figures.py <Pretendard ttf 폴더>"""
import glob, os, sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in glob.glob(sys.argv[1] + "/Pretendard-*.ttf"): fm.fontManager.addfont(f)
B, R, G, L = "#2a5bd7", "#d9482b", "#8a93a3", "#a9bff0"
plt.rcParams.update({"font.family": "Pretendard", "axes.unicode_minus": False, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": G, "legend.frameon": False})
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../images/ch22/')
os.makedirs(OUT, exist_ok=True)
def save(n): plt.tight_layout(); plt.savefig(OUT + n + '.svg'); plt.close()
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
def box(a, x, y, w, h, t, c=B, fs=9.5, fill='white', tc=None): a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=.08', fc=fill, ec=c, lw=1.4)); a.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=fs, color=tc or '#222')
def arr(a, p, q, c=G): a.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=11, color=c, lw=1.3, shrinkA=0, shrinkB=0))
def canvas(w, h, X, Y): f, a = plt.subplots(figsize=(w, h)); a.set_xlim(0, X); a.set_ylim(0, Y); a.axis('off'); return a
# 1 검색 방법 비교 (ex02_evaluate.py의 결과)
f, a = plt.subplots(figsize=(6, 2.5)); N = ['BM25(공백)', 'BM25(형태소)', '벡터', '하이브리드']; top, hit = [6, 10, 15, 12], [7, 13, 16, 14]; y = np.arange(4)[::-1]
a.barh(y + .19, hit, .36, color=L, label='3등 안에 정답'); a.barh(y - .19, top, .36, color=B, label='1등이 정답')
for i in range(4): a.text(hit[i] + .2, y[i] + .19, hit[i], va='center', fontsize=9); a.text(top[i] + .2, y[i] - .19, top[i], va='center', fontsize=9)
a.set_yticks(y, N); a.set_xlim(0, 17); a.set_xlabel('맞힌 질문 수 (16개 가운데)'); a.legend(loc='upper center', bbox_to_anchor=(.45, 1.2), ncol=2, fontsize=9); save('score')
# 2 고쳐 쓰고 찾기
a = canvas(6.8, 1.7, 13.6, 3.4); S = [('요금은요?', B, '#e6edfc'), ('고쳐 쓰기', R, '#fbe3dc'), ('스터디룸 요금은\n얼마예요?', B, '#e6edfc'), ('검색', G, 'white'), ('답하기', R, '#fbe3dc')]
X = [.1, 2.9, 5.7, 9.2, 11.4]; WD = [2, 2, 2.7, 1.4, 1.9]
for i, (t, c, fl) in enumerate(S):
    box(a, X[i], .7, WD[i], 1.1, t, c, 9.5, fl)
    if i < 4: arr(a, (X[i] + WD[i] + .05, 1.25), (X[i + 1] - .05, 1.25))
a.text(3.9, 2.95, '지난 질문', ha='center', fontsize=9.5, color=G); arr(a, (3.9, 2.8), (3.9, 1.85)); save('rewrite')
