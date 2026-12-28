import torch

x, y = torch.tensor(2.0), torch.tensor(10.0)
w = torch.tensor(3.0, requires_grad=True)      # 기울기를 구할 값이라고 표시한다

loss = (y - w * x) ** 2                        # (10 - 6)의 제곱
print('loss :', loss)

loss.backward()                                # loss를 w로 미분한다
print('기울기 :', w.grad)                      # 2 * (10 - 6) * (-2) = -16

# 지우지 않고 한 번 더 하면 쌓인다
loss = (y - w * x) ** 2
loss.backward()
print('한 번 더 :', w.grad)

# 기록이 필요 없을 때
with torch.no_grad():
    print('no_grad :', (y - w * x) ** 2)
