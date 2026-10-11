"""Metrics + paired bootstrap (20k) for the pre-registered arms. Usage: python analyse.py <seed>"""
from common import *
import json, sys
import numpy as np, pandas as pd
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
D = OUT / f'seed{SEED}'
R = pd.read_csv(D / 'monthly_policy_returns.csv', index_col=0, parse_dates=True)
R = R[R.index >= pd.Timestamp('2020-11-01')]            # drop partial Oct-2020 epoch (pre-registered)
R = R.dropna()
RF_M = (1 + .0278) ** (1 / 12) - 1
arms = [c for c in R.columns]
def sharpe(x): return (x.mean() - RF_M) / x.std(ddof=1)
n = len(R)
summary = {a: dict(sharpe=float(sharpe(R[a])), mean=float(R[a].mean()), median=float(R[a].median()),
                   std=float(R[a].std()), ann_sharpe=float(sharpe(R[a]) * np.sqrt(12)),
                   alpha_mean_vs_index=float((R[a] - R['_index_hodl']).mean()),
                   cum_return=float((1 + R[a]).prod() - 1)) for a in arms}
rng = np.random.default_rng(20261011)
idx = rng.integers(0, n, size=(20000, n))
def boot(a, b):
    xa, xb = R[a].values[idx], R[b].values[idx]
    sa = (xa.mean(1) - RF_M) / xa.std(1, ddof=1); sb = (xb.mean(1) - RF_M) / xb.std(1, ddof=1)
    d = sa - sb; dm = xa.mean(1) - xb.mean(1)
    return dict(d_sharpe=float(sharpe(R[a]) - sharpe(R[b])), ci_lo=float(np.percentile(d, 2.5)),
                ci_hi=float(np.percentile(d, 97.5)), p_better=float((d > 0).mean()),
                d_mean=float(R[a].mean() - R[b].mean()), d_mean_ci=[float(np.percentile(dm, 2.5)), float(np.percentile(dm, 97.5))],
                p_mean_better=float((dm > 0).mean()))
pairs = [('A_prod_equal', 'D1_buyhold_1x'), ('A_prod_equal', 'D2_MA_default'), ('B_all7_equal', 'A_prod_equal'),
         ('C_all7_minvar', 'A_prod_equal'), ('C_all7_minvar', 'B_all7_equal'), ('A_prod_equal', '_index_hodl')]
comps = {f'{a} vs {b}': boot(a, b) for a, b in pairs}
se = 1 / np.sqrt(n)                      # Lo (2002) iid SE of a monthly Sharpe near 0, as in #54
N_CONFIGS = 5
out = dict(seed=SEED, n_epochs=n, first_epoch=str(R.index[0]), last_epoch=str(R.index[-1]),
           n_configs_evaluated=N_CONFIGS, sharpe_se_naive=float(np.sqrt((1 + 0.5 * summary['A_prod_equal']['sharpe'] ** 2) / n)),
           noise_floor_se_scaled_from_54=float(0.087 * np.sqrt(132 / n)),
           expected_max_noise_sharpe_N5=float(se * np.sqrt(2 * np.log(N_CONFIGS))),
           summary=summary, comparisons=comps)
json.dump(out, open(D / 'significance.json', 'w'), indent=1)
pd.DataFrame(summary).T.to_csv(D / 'arm_summary.csv')
pd.DataFrame(comps).T.to_csv(D / 'paired_bootstrap.csv')
print(json.dumps(out, indent=1))
