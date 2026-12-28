"""24장 그림 생성: python figures.py <Pretendard ttf 폴더>"""
import glob, os, sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in glob.glob(sys.argv[1] + "/Pretendard-*.ttf"): fm.fontManager.addfont(f)
B, R, G, L = "#2a5bd7", "#d9482b", "#8a93a3", "#a9bff0"
plt.rcParams.update({"font.family": "Pretendard", "axes.unicode_minus": False, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": G, "legend.frameon": False})
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../images/ch24/')
os.makedirs(OUT, exist_ok=True)
def save(n): plt.tight_layout(); plt.savefig(OUT + n + '.svg'); plt.close()
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
def box(a, x, y, w, h, t, c=B, fs=9.5, fill='white', tc=None): a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=.08', fc=fill, ec=c, lw=1.4)); a.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=fs, color=tc or '#222')
def arr(a, p, q, c=G): a.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=11, color=c, lw=1.3, shrinkA=0, shrinkB=0))
def canvas(w, h, X, Y): f, a = plt.subplots(figsize=(w, h)); a.set_xlim(0, X); a.set_ylim(0, Y); a.axis('off'); return a
# 1 도구 호출의 순서
a = canvas(6.6, 3.1, 13.2, 6.2)
for x, t, c, f in [(1.6, '우리 코드', B, '#e6edfc'), (6.6, '언어 모델', R, '#fbe3dc'), (11.6, '도구(함수)', G, 'white')]: box(a, x - 1.3, 5.1, 2.6, .9, t, c, 10, f); a.plot([x, x], [.2, 5.05], color=G, lw=1, ls=':')
for i, (p, q, t, c) in enumerate([(1.6, 6.6, '질문 + 도구 설명서', B), (6.6, 1.6, 'search_library를 불러 줘', R), (1.6, 11.6, '실행', B), (11.6, 1.6, '결과', G), (1.6, 6.6, '지금까지의 대화 + 결과', B), (6.6, 1.6, '답', R)]):
    y = 4.2 - i * .78; arr(a, (p, y), (q, y), c); a.text((1.6 + (6.6 if i not in (2, 3) else 6.6)) / 2, y + .08, t, ha='center', va='bottom', fontsize=9, color='#222', bbox=dict(fc='white', ec='none', pad=.6))
save('call')
# 2 에이전트 순환
a = canvas(6, 2.2, 12, 4.4); box(a, 3.2, 1.6, 2.8, 1.1, '언어 모델', R, 10.5, '#fbe3dc'); box(a, 8.2, 1.6, 2.8, 1.1, '도구', B, 10.5, '#e6edfc')
arr(a, (1.6, 2.15), (3.15, 2.15)); a.text(1.5, 2.15, '질문', ha='right', va='center', fontsize=10); arr(a, (6.05, 2.45), (8.15, 2.45), R); arr(a, (8.15, 1.85), (6.05, 1.85), B); a.text(7.1, 2.6, '요청', ha='center', fontsize=9, color=R); a.text(7.1, 1.4, '결과', ha='center', fontsize=9, color=B)
arr(a, (4.6, 1.55), (4.6, .7)); a.text(4.6, .55, '요청이 없으면 답', ha='center', va='top', fontsize=10); save('agent')
