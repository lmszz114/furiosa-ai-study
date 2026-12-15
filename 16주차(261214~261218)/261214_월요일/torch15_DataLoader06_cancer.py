import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.model_selection import train_test_split
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler,OneHotEncoder

# import warnings
# warnings.filterwarnings("ignore")

######### 랜덤 고정 #########################
import random

SEED = 333
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
#############################################

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")

print("torch:", torch.__version__," 사용 Device: ", DEVICE)

#1. 데이터
datasets = load_breast_cancer(as_frame=True)

x = np.array(datasets.data)
y = np.array(datasets.target)

# ohe = OneHotEncoder()
# y = ohe.fit_transform(y.reshape(-1,1))

# print(y)

random_num = 333
x_train, x_test, y_train, y_test = train_test_split(x, y, 
                                                    train_size=0.7, #디폴트 1 - train_size
                                                    # test_size=0.3, #디폴트 = 0.25
                                                    # shuffle=True, #디폴트 =True
                                                    random_state=random_num,
                                                    stratify=y,
                                                    )

print(x_train.shape)

#요즘엔 요거 쓴다.
# x = torch.tensor(x,dtype=torch.float32)
# y = torch.tensor(y,dtype=torch.float32)

# ############ Standard Scaling #############
# x_mean = torch.mean(x,0)
# x_std = torch.std(x,0)
# x  = (x - x_mean)/x_std
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

# print(y_train)
# print(y_train.shape)
# exit()


# ###########################################
x_train = torch.FloatTensor(x_train).to(DEVICE)
y_train = torch.FloatTensor(y_train).unsqueeze(1).to(DEVICE)

x_test = torch.FloatTensor(x_test).to(DEVICE)
y_test = torch.FloatTensor(y_test).unsqueeze(1).to(DEVICE)

################### torch 데이터셋 만들기 ######################
from torch.utils.data import TensorDataset #x,y 합치기
from torch.utils.data import DataLoader #Batch 정의

# 1. x y 합치기
train_set = TensorDataset(x_train, y_train)
test_set = TensorDataset(x_test,y_test)

#2. Batch 정의
train_loader = DataLoader(train_set, 100, shuffle=True,)
test_loader = DataLoader(test_set, 100, shuffle=False,)
# print("##############이터레이터블################")
# print(len(train_loader)) #4
# print(len(train_loader)) #
# for t in train_loader:
#     print(t)
#     break

# bbb = iter(train_loader)
# bbb.next() #파이썬 버전 업 되면서 없어졌음
# aaa = next(bbb)
# print(aaa)



# print(train_set)
# <torch.utils.data.dataset.TensorDataset object at 0x733628c95b50>
# print(type(train_set))
# print(len(train_set)) #398
# print(train_set[0])
# (tensor([ 1.9668e+00,  4.5548e-01,  2.0158e+00,  2.0972e+00,  8.3633e-01,
#          1.1167e+00,  1.7025e+00,  1.7127e+00,  1.4194e-01, -9.6481e-02,
#          8.2816e-01, -1.3626e-03,  8.1866e-01,  1.1380e+00, -1.3732e-01,
#          1.4370e-01,  3.5394e-01,  5.1332e-01, -1.0977e+00, -1.7964e-02,
#          1.6593e+00,  8.1175e-01,  1.7396e+00,  1.6895e+00,  5.7233e-01,
#          6.3612e-01,  1.1342e+00,  1.4888e+00, -6.5113e-01,  3.1984e-01],
#        device='cuda:0'), tensor([0.], device='cuda:0'))

# exit()
#2. 모델 구성
class Model(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        # super(Model,self).__init__() #super().__init__() 같음
        self.linear1 = nn.Linear(input_dim,64)
        self.linear2 = nn.Linear(64,32)
        self.linear3 = nn.Linear(32,16)
        self.linear4 = nn.Linear(16,8)
        self.linear5 = nn.Linear(8,output_dim)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
        self.dropout = nn.Dropout(0.2)

    def forward(self, x): # 모델 구성
        x = self.linear1(x)
        x = self.relu(x)
        x = self.linear2(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.linear3(x)
        x = self.relu(x)
        x = self.linear4(x)
        x = self.linear5(x)
        x = self.sigmoid(x)
        return x

model = Model(30,1).to(DEVICE)

# exit()
#3. 컴파일 훈련
# criterion = nn.CrossEntropyLoss() #sparse categorical cross entropy + softmax
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

def train(model, criterion, optimizer, loader):
    model.train() #훈련모드(디폴트)

    total_loss = 0

    for x_batch, y_batch in loader:
        optimizer.zero_grad()

        hypothesis = model(x_batch) #여기까지 순전파

        loss = criterion(hypothesis, y_batch) #loss = mse() 시그마(y-hypothesis)^2/n
        loss.backward() #기울기(gradient)값 계산. 기울기 = 로스를 W로 미분

        optimizer.step() #가중치 갱신
        total_loss += loss.item()
    
    return total_loss / len(loader)

epochs = 100
for epoch in range(1,epochs+1):
    loss = train(model,criterion,optimizer,train_loader)
    print("epoch:{}, loss:{}".format(epoch,loss))

#4. 평가 예측
def evaluate(model, criterion, loader):
    model.eval()  # 평가모드: dropout, batch normalization 비활성화

    total_loss = 0
    y_pred = []
    y_test = []

    with torch.no_grad():
        for x_batch, y_batch in loader:
            y_predict = model(x_batch)
            loss = criterion(y_predict, y_batch)
            total_loss += loss.item()

            y_pred.append(y_predict)
            y_test.append(y_batch)

    y_pred = torch.cat(y_pred, dim=0).cpu().numpy()
    y_test = torch.cat(y_test, dim=0).cpu().numpy()

    return total_loss / len(loader), y_pred, y_test

last_loss, y_pred, y_test = evaluate(model, criterion, test_loader)
print("\n최종 loss: ", last_loss)
# print(model(x_test[0]))

# print(type(y_pred))
# exit()


y_pred = np.round(y_pred)
acc = accuracy_score(y_test,y_pred)

print("acc: ",acc)

# 최종 loss:  0.14532972872257233
# acc:  0.9707602339181286