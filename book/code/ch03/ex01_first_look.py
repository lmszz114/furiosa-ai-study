import pandas as pd

path = './data/ddarung/'

train_csv = pd.read_csv(path + 'train.csv', index_col=0)
test_csv = pd.read_csv(path + 'test.csv', index_col=0)
submission = pd.read_csv(path + 'submission.csv', index_col=0)

print('train      :', train_csv.shape)
print('test       :', test_csv.shape)
print('submission :', submission.shape)

print(train_csv.iloc[:3, :4])           # 앞의 세 행, 네 열만
print(train_csv.isna().sum())           # 열마다 빈 값 세기
