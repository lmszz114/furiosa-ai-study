import numpy as np
import pandas as pd

days = pd.date_range('2026-11-11', periods=8)
ts = pd.Series([np.nan, 2, np.nan, np.nan, 8, 10, 14, np.nan], index=days)

print(pd.DataFrame({'원본': ts, '보간': ts.interpolate()}))
