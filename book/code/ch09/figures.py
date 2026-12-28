"""9장 그림 생성: python figures.py <Pretendard ttf 폴더>"""
import glob, os, sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in glob.glob(sys.argv[1] + "/Pretendard-*.ttf"): fm.fontManager.addfont(f)
B, R, G, L = "#2a5bd7", "#d9482b", "#8a93a3", "#a9bff0"
plt.rcParams.update({"font.family": "Pretendard", "axes.unicode_minus": False, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": G, "legend.frameon": False})
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../images/ch09/')
os.makedirs(OUT, exist_ok=True)
def save(n): plt.tight_layout(); plt.savefig(OUT + n + '.svg'); plt.close()
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
def box(a, x, y, w, h, t, c=B, fs=9.5, fill='white', tc=None): a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=.08', fc=fill, ec=c, lw=1.4)); a.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=fs, color=tc or '#222')
def arr(a, p, q, c=G): a.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=11, color=c, lw=1.3, shrinkA=0, shrinkB=0))
def canvas(w, h, X, Y): f, a = plt.subplots(figsize=(w, h)); a.set_xlim(0, X); a.set_ylim(0, Y); a.axis('off'); return a
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import RandomFlip, RandomRotation, RandomTranslation, RandomZoom
from tensorflow.keras.utils import img_to_array, load_img
file = sorted(glob.glob('./data/flowers/sunflowers/*.jpg'))[0]; print(file)
print([l.strip() for l in open('./data/flowers/LICENSE.txt', encoding='utf-8') if os.path.basename(file) in l])

# 1 증강 결과
tf.keras.utils.set_random_seed(4); x = img_to_array(load_img(file, target_size=(160, 160)))
aug = Sequential([RandomFlip('horizontal'), RandomRotation(.1), RandomTranslation(.1, .1), RandomZoom(.2)])
out = np.array(aug(np.repeat(x[None], 7, 0), training=True)); fig, ax = plt.subplots(2, 4, figsize=(6.8, 3.6))
for i, a in enumerate(ax.flat): a.imshow((x if i == 0 else out[i - 1]).clip(0, 255).astype('uint8')); a.axis('off'); a.set_title('원본' if i == 0 else f'변형 {i}', fontsize=9.5)
save('augment')

# 2 새는 순서와 안전한 순서
a = canvas(6.8, 2.5, 13.6, 5)
a.text(.1, 4.6, '잘못된 순서', color=R, fontsize=10.5); a.text(.1, 2.1, '올바른 순서', color=B, fontsize=10.5)
for y, c, T in [(3.2, R, ['전체 사진', '변형해서 늘리기', '훈련 / 평가로 나누기', '평가 사진의\n변형본이 훈련에 섞인다']), (.7, B, ['전체 사진', '훈련 / 평가로 나누기', '훈련 사진만\n변형해서 늘리기', '평가는 처음 보는\n원본으로 한다'])]:
    for i, t in enumerate(T):
        box(a, .1 + i * 3.45, y, 2.95, 1.1, t, c, 8.8, '#fdf1ed' if c == R and i == 3 else 'white')
        if i: arr(a, (.1 + i * 3.45 - .47, y + .55), (.1 + i * 3.45 - .04, y + .55))
save('order')

# 3 예측해 본 두 사진 (모두 평가용)
fig, ax = plt.subplots(1, 2, figsize=(4.6, 2.3))
for a, n, t in zip(ax, ['1297092593_e573c0a3d6', '1267876087_a1b3c63dc9'], ['사진 A', '사진 B']): a.imshow(load_img(f'./data/flowers/sunflowers/{n}.jpg', target_size=(200, 200))); a.axis('off'); a.set_title(t, fontsize=10)
save('photos')
