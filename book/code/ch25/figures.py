"""25장 그림 생성: python figures.py <Pretendard ttf 폴더>"""
import glob, os, sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in glob.glob(sys.argv[1] + "/Pretendard-*.ttf"): fm.fontManager.addfont(f)
B, R, G, L = "#2a5bd7", "#d9482b", "#8a93a3", "#a9bff0"
plt.rcParams.update({"font.family": "Pretendard", "axes.unicode_minus": False, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": G, "legend.frameon": False})
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../images/ch25/')
os.makedirs(OUT, exist_ok=True)
def save(n): plt.tight_layout(); plt.savefig(OUT + n + '.svg'); plt.close()
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
def box(a, x, y, w, h, t, c=B, fs=9.5, fill='white', tc=None): a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=.08', fc=fill, ec=c, lw=1.4)); a.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=fs, color=tc or '#222')
def arr(a, p, q, c=G): a.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=11, color=c, lw=1.3, shrinkA=0, shrinkB=0))
def canvas(w, h, X, Y): f, a = plt.subplots(figsize=(w, h)); a.set_xlim(0, X); a.set_ylim(0, Y); a.axis('off'); return a
a = canvas(6.6, 2.5, 13.2, 5)
box(a, .1, 1.5, 3, 2, '내 컴퓨터\n\n편집기, 터미널'); arr(a, (3.1, 2.5), (5.3, 2.5)); a.text(4.2, 2.8, 'SSH\n(키로 인증)', ha='center', fontsize=8.5)
box(a, 5.3, .2, 7.8, 4.6, '', G); a.text(9.2, 4.35, 'NPU 서버(리눅스)', ha='center', fontsize=9.5)
box(a, 5.6, 1.5, 2, 2, '파이썬 코드\n\nopenai'); box(a, 8.5, 1.5, 2, 2, '추론 서버\n\n8000번 포트'); box(a, 11.2, 1.5, 1.6, 2, 'NPU\n\n가중치', R)
arr(a, (7.6, 2.8), (8.5, 2.8)); arr(a, (8.5, 2.2), (7.6, 2.2)); arr(a, (10.5, 2.8), (11.2, 2.8)); arr(a, (11.2, 2.2), (10.5, 2.2)); a.text(8.05, 3.05, '질문', ha='center', fontsize=8); a.text(8.05, 1.7, '답', ha='center', fontsize=8)
a.text(9.2, .7, 'furiosa-llm serve가 띄운다', ha='center', fontsize=8.5, color='#555'); save('server')

f, a = plt.subplots(figsize=(6, 1.7)); a.barh(['계산하기', '가중치 읽기'], [.03, 5.05], color=[B, R], height=.5)
a.text(.1, 0, '0.03밀리초', va='center'); a.text(5.12, 1, '5.05밀리초', va='center'); a.set_xlim(0, 6.2); a.set_xlabel('토큰 하나를 만드는 데 드는 최소 시간(밀리초)'); save('bandwidth')

a = canvas(6.6, 1.9, 13.2, 3.8)
for x, t, c in [(.1, '허깅페이스 모델\n\n가중치 + 설정', B), (3.6, 'fxb build\n\n오래 걸린다', G), (7.1, '.fxb 파일\n\nNPU용 프로그램', R), (10.6, 'serve\n\n바로 뜬다', B)]: box(a, x, .9, 2.5, 2, t, c)
for x in (2.6, 6.1, 9.6): arr(a, (x, 1.9), (x + 1, 1.9))
a.text(6.6, .25, '한 번 만들어 두면 다시 만들지 않는다', ha='center', fontsize=8.5, color='#555'); save('fxb')
