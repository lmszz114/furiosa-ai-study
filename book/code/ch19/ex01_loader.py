import torch
from torch.utils.data import DataLoader, TensorDataset

x = torch.arange(10.).unsqueeze(1)                 # 0 ~ 9
y = x * 10
dataset = TensorDataset(x, y)
print('개수 :', len(dataset), '/ 첫 샘플 :', dataset[0])

torch.manual_seed(1)
loader = DataLoader(dataset, batch_size=4, shuffle=True)
print('배치 수 :', len(loader))
for epoch in (1, 2):
    print('epoch', epoch)
    for x_batch, y_batch in loader:
        print('  x', x_batch.squeeze(1).tolist(), '/ y', y_batch.squeeze(1).tolist())
