import numpy as np

def softmax(z):
    e = np.exp(z - np.max(z))      # 최댓값을 빼도 결과는 같고 값이 넘치지 않는다
    return e / e.sum()

z = np.array([1.0, 2.0, 7.0])
p = softmax(z)
print('확률 :', p.round(4), '합 :', round(p.sum(), 4))
print('판정 :', np.argmax(p))

for name, y in [('정답이 2', [0, 0, 1]), ('정답이 1', [0, 1, 0])]:
    print(name, '-> loss :', round(-np.sum(np.array(y) * np.log(p)), 4))
