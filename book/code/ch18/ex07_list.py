import torch.nn as nn

class Wrong(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [nn.Linear(4, 4) for _ in range(3)]                 # 그냥 리스트

class Right(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(4, 4) for _ in range(3))

for Model in (Wrong, Right):
    count = sum(p.numel() for p in Model().parameters())
    print(Model.__name__, '가중치 개수 :', count)
