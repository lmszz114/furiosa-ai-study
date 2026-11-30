import torch
import torch.nn as nn

device = 'cuda' if torch.cuda.is_available() else 'cpu'

torch.set_default_device(device)

x = torch.tensor([[1.], [2.], [3.]])
y = torch.tensor([[2.], [4.], [6.]])

model = nn.Linear(1, 1) # y=wx+b

hypothesis = model(x)

print(x.device)
print(y.device)
print(hypothesis.device)