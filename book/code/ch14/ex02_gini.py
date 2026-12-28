import numpy as np

def gini(y):
    p = np.unique(y, return_counts=True)[1] / len(y)     # 종류별 비율
    return 1 - np.sum(p ** 2)

print('한 종류뿐   :', gini([0, 0, 0, 0]))
print('반반        :', gini([0, 0, 1, 1]))
print('세 종류 고루:', round(gini([0, 1, 2]), 4))

# 길이를 기준으로 두 무리로 나눌 때 어디서 자르는 것이 가장 좋을까
length = np.array([1.0, 1.5, 2.0, 4.0, 4.5, 5.0])
y = np.array([0, 0, 0, 1, 1, 0])
print('나누기 전 :', round(gini(y), 4))
for cut in (length[:-1] + length[1:]) / 2:
    left, right = y[length <= cut], y[length > cut]
    after = (len(left) * gini(left) + len(right) * gini(right)) / len(y)
    print(f'{cut:.2f}에서 나누기 : {after:.4f}')
