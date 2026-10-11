"""Quantify the env-vs-training window mismatch for the LIVE production checkpoints (read-only).
RLTradingEnv._slice_rolling_window strides the 60-min env series by sampling_rate_minutes/60 bars
(c: 14, d: 70), which assumed 14 bars per trading day (the old (8,22) operating hours). With (9,18) the
env series has 9 bars/day, so the live c/d windows span ~1.56x more calendar time than in training."""
from common import *
import json
import numpy as np, pandas as pd
from src.pipeline.predictors import PredictorManager
from src.pipeline.rl_environments import RLTradingEnv
from src.pipeline.financial_products import KOCertificateSet
dm = make_data_manager()
pm = PredictorManager(data_manager=dm, initialisation_dir=SAVED_MODELS, recursive=True, not_older_than_n_days=30)
preds = {p: pm.get_predictors_by_type_sorted(architecture='LSTM', preset_type=p, return_instances=True, k_best=1)[0]
         for p in ['c1', 'c2', 'd1', 'd2', 'd3']}
price = dm.env_interp_prices; vol = dm.env_interp_volume
steps = [ts for ts in price.index if ts.hour == 16][-260:]       # last ~year of daily decision steps
class _E(RLTradingEnv):  # only the slicing helpers are used; avoid full env construction
    def __init__(self): self._price_series = price; self._volume_series = vol; self.price_sampling_rate_minutes = 60
env = _E.__new__(_E); _E.__init__(env)
out = {}
for p, pr in preds.items():
    cat = p[0]; ser = pr.price_series; vser = dm.d_interp_volume if cat == 'd' else None
    live, native = [], []
    for ts in steps:
        try:
            xi = env._slice_rolling_window(price, pr, ts)
            kw = {'volume_input': env._slice_rolling_window(vol, pr, ts)} if pr.use_volume_feature else {}
            pl, _ = pr.predict(xi, dtype='numpy', **kw); lv = pl[-1] / xi.iloc[-1] - 1
            xn = ser[ser.index < ts].iloc[-pr.rolling_window_size:]
            kwn = {'volume_input': vser.reindex(xn.index)} if pr.use_volume_feature else {}
            pn, _ = pr.predict(xn, dtype='numpy', **kwn); live.append(lv); native.append(pn[-1] / xn.iloc[-1] - 1)
        except Exception as e:
            live.append(np.nan); native.append(np.nan); print('ERR', p, ts, repr(e)[:200])
    l, n = np.array(live), np.array(native); ok = ~np.isnan(l) & ~np.isnan(n)
    out[p] = dict(n=int(ok.sum()), corr=float(np.corrcoef(l[ok], n[ok])[0, 1]), mean_live=float(l[ok].mean()),
                  mean_native=float(n[ok].mean()), std_live=float(l[ok].std()), std_native=float(n[ok].std()),
                  sign_agree=float((np.sign(l[ok]) == np.sign(n[ok])).mean()),
                  live_window_span_days=None)
    xi = env._slice_rolling_window(price, pr, steps[-1])
    out[p]['live_window'] = [str(xi.index[0]), str(xi.index[-1]), len(set(price.loc[xi.index[0]:xi.index[-1]].index.date))]
    xn = ser[ser.index < steps[-1]].iloc[-pr.rolling_window_size:]
    out[p]['native_window'] = [str(xn.index[0]), str(xn.index[-1]), int(len(xn))]
    print(p, json.dumps(out[p]), flush=True)
json.dump(out, open(OUT / 'env_stride_mismatch.json', 'w'), indent=1)
