import pandas as pd

df = pd.DataFrame(
    [['사과', 1000, 30],
     ['배', 2500, 12],
     ['귤', 500, 80],
     ['포도', 4000, 7]],
    index=['a01', 'a02', 'b01', 'b02'],
    columns=['과일', '가격', '재고'],
)
print(df)

print(df['가격']['b01'])         # 열을 고르고 행을 고른다
print(df.loc['b01', '가격'])     # 이름으로 행, 열
print(df.iloc[2, 1])             # 번호로 행, 열

print(df.iloc[1:3, 1])           # 1번, 2번 행 (3번은 빠진다)
print(df.loc['a02':'b01', '가격'])   # a02부터 b01까지 (끝도 들어간다)
print(df[df['재고'] < 20])       # 조건에 맞는 행만
