import pandas as pd
import torch.nn as nn
from sklearn.model_selection import train_test_split

class Model(nn.Module):
    def __init__(self, input_dim, drop=0.1):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(), nn.Dropout(drop),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(drop),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.layers(x)

def load_bike():
    """14장과 똑같이 나눈 자전거 데이터"""
    df = pd.read_csv('./data/bike/train.csv')
    date = pd.to_datetime(df['datetime'])
    df['hour'], df['weekday'] = date.dt.hour, date.dt.day_of_week
    df['month'], df['year'] = date.dt.month, date.dt.year
    x = df.drop(columns=['datetime', 'casual', 'registered', 'count'])
    return train_test_split(x, df['count'], train_size=0.75, random_state=1)
