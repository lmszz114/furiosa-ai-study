import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()                         # 반드시 첫 줄에 쓴다
        self.linear1 = nn.Linear(input_dim, 32)    # 쓸 층을 준비한다
        self.linear2 = nn.Linear(32, 32)
        self.linear3 = nn.Linear(32, output_dim)
        self.relu = nn.ReLU()

    def forward(self, x):                          # 데이터가 지나갈 길을 정한다
        x = self.relu(self.linear1(x))
        x = x + self.relu(self.linear2(x))         # 입력을 더해 주는 지름길
        return self.linear3(x)

model = Model(4, 3)
print(model)
print('출력 모양 :', model(torch.randn(8, 4)).shape)
print('가중치 개수 :', sum(p.numel() for p in model.parameters()))
