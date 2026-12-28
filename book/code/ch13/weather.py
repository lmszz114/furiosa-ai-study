"""예나 기후 데이터를 여러 갈래 입력과 정답으로 준비한다"""
import numpy as np
import pandas as pd

PAST, FUTURE = 48, 12

def load():
    df = pd.read_csv('./data/jena/jena_climate_2009_2016.csv', index_col=0)
    df.index = pd.to_datetime(df.index, format='%d.%m.%Y %H:%M:%S')
    df = df[~df.index.duplicated()].sort_index()
    df = df[df.index.minute == 0].loc['2013':]         # 정각만, 최근 4년만
    for c in ('wv (m/s)', 'max. wv (m/s)'):
        df[c] = df[c].clip(lower=0)
    data = df.to_numpy('float32')
    n = len(data)
    a, b = int(n * 0.7), int(n * 0.85)
    data = (data - data[:a].mean(axis=0)) / data[:a].std(axis=0)

    hour, day = df.index.hour, df.index.dayofyear      # 달력 정보는 원으로 바꾼다
    clock = np.stack([np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
                      np.sin(2 * np.pi * day / 365), np.cos(2 * np.pi * day / 365)],
                     axis=1).astype('float32')
    temp = df['T (degC)'].to_numpy('float32')
    humid = df['rh (%)'].to_numpy('float32')

    def make(start, end):
        last = np.arange(start + PAST - 1, end - FUTURE)
        goal = last + FUTURE
        return {'past': np.stack([data[i - PAST + 1:i + 1] for i in last]),
                'clock': clock[goal],          # 예보할 시각은 미리 알 수 있다
                'temp': temp[goal], 'humid': humid[goal]}
    return make(0, a), make(a, b), make(b, n)
