import joblib
import torch
from sklearn.metrics import r2_score
from bike_model import Model, load_bike

_, x_test, _, y_test = load_bike()
scaler = joblib.load('./save/bike_scaler.joblib')

state = torch.load('./save/bike.pt', map_location='cpu')   # 가중치만 들어 있다
print('이름과 모양 :', [(k, tuple(v.shape)) for k, v in state.items()][:2])

model = Model(x_test.shape[1])                     # 같은 구조를 먼저 만들고
model.load_state_dict(state)                       # 가중치를 채운다
model.eval()
with torch.no_grad():
    y_predict = model(torch.tensor(scaler.transform(x_test), dtype=torch.float32))
print('평가 R2 :', round(r2_score(y_test, y_predict.squeeze(1)), 4))
