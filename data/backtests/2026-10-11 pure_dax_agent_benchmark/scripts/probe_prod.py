from common import *
import pandas as pd, numpy as np
from src.pipeline.predictors import PredictorManager
from src.pipeline.rl_environments import RLTradingEnv
from src.pipeline.financial_products import KOCertificateSet
from src.utils import file_management as filemgmt
dm = make_data_manager()
pm = PredictorManager(data_manager=dm, initialisation_dir=SAVED_MODELS, recursive=True, not_older_than_n_days=30)
preds = {}
for p in ['b1','b2','c1','c2','d1','d2','d3']:
    pr = pm.get_predictors_by_type_sorted(architecture='LSTM', preset_type=p, return_instances=True, k_best=1)[0]
    preds[p] = pr
    d = pm.get_predictor(pr.name)
    print(p, pr.name, '|', Path(d['file_path']).name[:60], '| repr', pr.input_representation, 'dropout', pr.dropout,
          'vol', pr.use_volume_feature, 'SR', pr.sampling_rate_minutes, 'RW', pr.rolling_window_size, 'FH', pr.forecast_horizon,
          'hour', pr.daily_prediction_hour, 'lambda_dir', getattr(pr,'lambda_dir',None), 'wd', getattr(pr,'weight_decay',None),
          'valsplit', getattr(pr,'validation_split',None), 'series', len(pr.price_series), pr.price_series.index.min(), pr.price_series.index.max())
# stride check: env window for c1 vs native c series window
ts = pd.Timestamp('2025-06-11 16:00')
env_series = dm.env_interp_prices
class Dummy: pass
for p in ['c1','d1']:
    pr = preds[p]
    stride = int(pr.sampling_rate_minutes / 60)
    idx = np.argwhere(env_series[:ts])[-1].item()
    start = int(idx - pr.rolling_window_size * stride)
    w = env_series.iloc[start:idx:stride]
    print(p, 'env-window first/last dates', w.index[0], w.index[-1], 'n', len(w), 'span trading days', len(set(env_series.iloc[start:idx].index.date)))
    native = pr.price_series[:ts].iloc[-pr.rolling_window_size:]
    print(p, 'native window first/last', native.index[0], native.index[-1])
