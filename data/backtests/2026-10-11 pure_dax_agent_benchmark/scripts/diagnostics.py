"""Post-hoc diagnostics (not used for any selection): stance distribution of each arm's composite signal,
per-preset signal magnitudes and walk-forward fold quality, and a beta/alpha decomposition vs the index."""
from common import *
import json, pickle, sys
import numpy as np, pandas as pd
from src.pipeline.evaluation import stitch_fold_predictions
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
D = OUT / f'seed{SEED}'
PRESETS = ['b1', 'b2', 'c1', 'c2', 'd1', 'd2', 'd3']
HMIN = {'b1': 840, 'b2': 840, 'c1': 2520, 'c2': 4200, 'd1': 8400, 'd2': 12600, 'd3': 25200}
dm = make_data_manager(); price = dm.env_interp_prices
grid = pd.DatetimeIndex([t for t in price.index if t.hour == 15 and pd.Timestamp('2020-11-01') <= t <= pd.Timestamp('2026-07-31')])
pot, fold_q = {}, {}
for p in PRESETS:
    res = pickle.load(open(RESEARCH_MODELS / f'wf_{p}_seed{SEED}.pkl', 'rb'))
    s = stitch_fold_predictions(res)
    pot[p] = s.asof(grid) / HMIN[p] * 90 * 24 * 60          # MultiProductAgent's scaling to 90d
    fold_q[p] = dict(mean_hr=float(np.mean([r.hit_rate_val for r in res])), mean_auc=float(np.nanmean([r.dir_auc for r in res])),
                     n_collapsed=int(sum(r.collapsed for r in res)), n_folds=len(res),
                     mean_abs_raw_potential=float(np.abs(s).mean()), mean_abs_scaled=float(pot[p].abs().mean()),
                     mean_scaled=float(pot[p].mean()), up_share=float((s > 0).mean()))
P = pd.DataFrame(pot)
W = pd.DataFrame({k: v['weights'] for k, v in ((m['cutoff'], m) for m in json.load(open(D / 'minvar_weights.json')))}).T
W.index = pd.to_datetime(W.index)
wC = W.reindex(grid, method='ffill')[PRESETS]
comp = {'A_prod_equal': P[['c1', 'c2', 'd1', 'd2', 'd3']].mean(1), 'B_all7_equal': P[PRESETS].mean(1),
        'C_all7_minvar': (P[PRESETS] * wC.values).sum(1)}
T = (.0025, .0075, .015)
stance = {}
for a, c in comp.items():
    stance[a] = dict(long=float((c > T[0]).mean()), short=float((c < -T[0]).mean()), hold=float((c.abs() <= T[0]).mean()),
                     long_top_tier=float((c > T[2]).mean()), short_top_tier=float((c < -T[2]).mean()),
                     mean=float(c.mean()), median=float(c.median()))
R = pd.read_csv(D / 'monthly_policy_returns.csv', index_col=0, parse_dates=True)
R = R[R.index >= pd.Timestamp('2020-11-01')].dropna()
beta = {}
for a in [c for c in R.columns if c != '_index_hodl']:
    X = np.c_[np.ones(len(R)), R['_index_hodl'].values]; coef, *_ = np.linalg.lstsq(X, R[a].values, rcond=None)
    resid = R[a].values - X @ coef; se = np.sqrt(resid.var(ddof=2) * np.linalg.inv(X.T @ X).diagonal())
    beta[a] = dict(alpha_m=float(coef[0]), alpha_t=float(coef[0] / se[0]), beta=float(coef[1]),
                   corr=float(np.corrcoef(R[a], R['_index_hodl'])[0, 1]))
out = dict(fold_quality=fold_q, stance=stance, beta_alpha=beta,
           signal_corr=P.corr().round(3).to_dict())
json.dump(out, open(D / 'diagnostics.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
