import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

df = pd.read_csv('./data/bike/train.csv')
df['hour'] = pd.to_datetime(df['datetime']).dt.hour
columns = ['hour', 'temp', 'atemp', 'humidity', 'windspeed', 'workingday']
corr = df[columns + ['count']].corr()
print(corr['count'].drop('count').round(3).to_string())
print('temp와 atemp의 상관계수 :', round(corr.loc['temp', 'atemp'], 3))

y = df['count']
for drop in ([], ['atemp']):
    x = df[columns].drop(columns=drop)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, train_size=0.75, random_state=1)
    model = RandomForestRegressor(random_state=1, n_jobs=2).fit(x_train, y_train)
    print('뺀 열 :', drop, '/ R2 :', round(model.score(x_test, y_test), 4))
    for name, value in zip(x.columns, model.feature_importances_):
        print(f'   {name:<10} {value:.3f}')
