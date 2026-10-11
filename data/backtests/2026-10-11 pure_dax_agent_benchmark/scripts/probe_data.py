from common import *
import pandas as pd
dm = make_data_manager()
for name in ['env_interp_prices','b_real_intraday_prices','c_interp_prices','d_interp_prices']:
    s = getattr(dm, name)
    print(name, len(s), s.index.min(), s.index.max(), 'level last', round(s.iloc[-1],1), 'min', round(s.min(),1))
    if name in ('env_interp_prices','b_real_intraday_prices'):
        print('  hours:', sorted(pd.Series(s.index.hour).value_counts().to_dict().items()))
        print('  weekdays:', sorted(pd.Series(s.index.dayofweek).value_counts().to_dict().items()))
        print('  bars/day median', s.groupby(s.index.date).size().median())
    else:
        print('  head idx', list(s.index[:3]), 'diff mode', s.index.to_series().diff().mode().iloc[0])
for name in ['env_interp_volume','c_interp_volume','d_interp_volume']:
    try:
        v = getattr(dm, name); print(name, len(v), v.index.min(), v.index.max(), v.iloc[-3:].values)
    except Exception as e: print(name, 'ERR', e)
