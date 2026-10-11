"""Pre-registered agent-level benchmark on the pure-DAX series (2026-10-11).

Arms (fixed before any result was seen; NO grid search, n_configs_evaluated = 5):
  A  production: c1,c2,d1,d2,d3, equal weighting
  B  all 7 presets, equal weighting
  C  all 7 presets, min-variance weights (forecast_combination.combine_forecasts, scaling='sqrt' per #52,
     Ledoit-Wolf constant-variance target, w>=0), re-estimated once per eval year on walk-forward OOS
     errors whose targets resolved strictly before that year's start (expanding window)
  D1 buy-and-hold: always 'Buy long 1.0x - 2.0x' on the same synthetic product set / costs
  D2 MovingAverageAgent at its class defaults (20/60d, 2 MAs, same thresholds)
All predictor signals come from walk-forward-retrained ReplayPredictors (no production checkpoint is used).
"""
from common import *
import json, pickle, sys
import numpy as np, pandas as pd
from src.pipeline.predictors import ReplayPredictor
from src.pipeline.evaluation import stitch_fold_predictions
from src.pipeline.rl_environments import RLTradingEnv
from src.pipeline.rl_agents import MultiProductAgent, MovingAverageAgent
from src.pipeline.financial_products import KOCertificateSet
from src.pipeline.forecast_combination import combine_forecasts
from src.utils import file_management as filemgmt

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
PRESETS = ['b1', 'b2', 'c1', 'c2', 'd1', 'd2', 'd3']
GEOM = {'b1': (60, 16, True, 42, 14), 'b2': (60, 16, True, 70, 14), 'c1': (840, 16, True, 15, 3),
        'c2': (840, 16, True, 40, 5), 'd1': (4200, 16, True, 16, 2), 'd2': (4200, 16, True, 24, 3),
        'd3': (4200, 16, True, 48, 6)}
EVAL_START = pd.Timestamp('2020-11-01')       # pre-registered: first scored epoch; ~2y of OOS errors precede it
REPLAY_START = pd.Timestamp('2020-10-20')     # replay/env start; the partial Oct-2020 epoch is dropped from scoring
CUTOFFS = [REPLAY_START] + [pd.Timestamp(f'{y}-11-01') for y in range(2021, 2026)]  # annual weight re-estimation
OUTDIR = OUT / f'seed{SEED}'; OUTDIR.mkdir(exist_ok=True)
RF_M = (1 + .0278) ** (1 / 12) - 1             # run_env_backtest's own monthly risk-free

# --- production settings, read (never written) ---
cfg = filemgmt.TxtConfig(ROOT / 'input' / 'env_configuration.txt')
THRESH = tuple(cfg.get_as_type('potential_steps', 'float_list'))
PROD_SET = cfg.get_as_type('predictors_to_include', 'list')
assert THRESH == (.0025, .0075, .015), THRESH
assert PROD_SET == ['c1', 'c2', 'd1', 'd2', 'd3'], PROD_SET
ENV_KW = dict(trading_quantity_per_leverage_factor=2.5, sell_opposite_direction_if_no_cash=True,
              sell_all_opposite_products_if_no_cash=True, include_open_leverage_category=False,
              leverage_categories=(1.0, 2.0, 3.0, 4.0, 5.0))   # verbatim src/workflow.py; commission/cash/horizon = class defaults

dm = make_data_manager()
price = dm.env_interp_prices
assert 20000 < price.iloc[-1] < 30000, price.iloc[-1]   # pure DAX level, not the ~47 ETF proxy

# --- stitched walk-forward potentials + per-sample errors ---
replay, err_frames, wf_meta = {}, {}, {}
for p in PRESETS:
    res = pickle.load(open(RESEARCH_MODELS / f'wf_{p}_seed{SEED}.pkl', 'rb'))
    meta = json.load(open(RESEARCH_MODELS / f'wf_{p}_seed{SEED}.json'))
    wf_meta[p] = meta
    stitched = stitch_fold_predictions(res)
    sr, hour, before, rw, fh = GEOM[p]
    replay[p] = ReplayPredictor(name=f'WF_{p}', potential_series=stitched.loc[stitched.index[stitched.index <= REPLAY_START].max():],
                                rolling_window_size=rw, sampling_rate_minutes=sr, forecast_horizon=fh,
                                daily_prediction_hour=hour, predict_before_daily_prediction_hour=before)
    dates = pd.to_datetime(np.concatenate([r.dates_val for r in res]))
    pred = np.concatenate([r.predictions_val[:, -1] for r in res])
    targ = np.concatenate([r.targets_val[:, -1] for r in res])
    # conservative calendar time by which each sample's target has resolved
    buf = {'b': pd.Timedelta(days=6), 'c': pd.Timedelta(days=2 * fh + 4), 'd': pd.Timedelta(days=7 * fh + 7)}[p[0]]
    err_frames[p] = pd.DataFrame({'err': pred - targ, 'resolved_by': dates + buf}, index=dates)

# Pre-registered end rule: last complete calendar month before the EARLIEST replay coverage_end across all 7
# presets (d3's 6-week horizon ends its coverage first), so every arm runs the identical window and no
# predictor drops out of the observation vector (WALKFORWARD_RETRAIN_BENCHMARK_AGENDA.md §4.2 tail rule).
MIN_COV = min(r.coverage_end for r in replay.values())
EVAL_END = MIN_COV.to_period('M').to_timestamp() - pd.Timedelta(minutes=1)
env_price = price.loc[:EVAL_END]
print('coverage_end per preset:', {p: str(r.coverage_end) for p, r in replay.items()}, '-> EVAL_END', EVAL_END)

# daily decision grid = env step keys (the 15:00 bar the env hands a predict_before=True predictor)
grid = pd.DatetimeIndex(sorted({ts for ts in price.index if ts.hour == 15}))
H_DAYS = {p: GEOM[p][4] * GEOM[p][0] / 1440 for p in PRESETS}   # MultiProductAgent's own horizon convention

weight_rows, weight_meta = [], []
for cut in CUTOFFS:
    errs = {}
    for p in PRESETS:
        f = err_frames[p]; f = f[f.resolved_by < cut]
        g = grid[(grid >= f.index.min()) & (grid < cut)]
        errs[p] = f['err'].asof(g).dropna()
    out = combine_forecasts(errs, H_DAYS, reference_horizon_days=90, scaling='sqrt')
    weight_rows.append(pd.Series(out['weights'], name=cut))
    weight_meta.append(dict(cutoff=str(cut), n_samples=out['n_samples'], shrinkage=out['shrinkage'],
                            weights=out['weights']))
W = pd.DataFrame(weight_rows)[PRESETS]
print('min-variance weights by cutoff:\n', W.round(4))
json.dump(weight_meta, open(OUTDIR / 'minvar_weights.json', 'w'), indent=1, default=float)

# --- synthetic full-history certificate set (research-only, in memory) ---
gen_ts = []
for y in range(2018, 2027):
    for m in (1, 7):
        cand = price.index[(price.index >= pd.Timestamp(y, m, 1)) & (price.index.hour == 16)]
        if len(cand) and cand[0] <= EVAL_END: gen_ts.append(str(cand[0]))
products = KOCertificateSet(underlying_price_series=env_price, base_price_inference_timestamps=gen_ts,
                            n_products_per_direction=5, lowest_leverage=1.0, highest_leverage=5.0)

class ScheduledWeightAgent(MultiProductAgent):
    """explicit weights switched by env timestamp (weights fixed per eval year, estimated on prior data only)."""
    def __init__(self, env, schedule, names, **kw):
        self._env, self._sched, self._names = env, schedule, names
        super().__init__(weighting_scheme='explicit', predictor_weights=schedule.iloc[0][names].values, **kw)
    def get_decision(self, potential_estimates, *a, **k):
        ts = self._env.current_step_timestamp
        row = self._sched.loc[:ts]
        assert len(row), f'no weight vector estimated before {ts}'
        self._predictor_weights = row.iloc[-1][self._names].values.astype(float)
        self.weight_log.append((ts, row.index[-1]))
        return super().get_decision(potential_estimates, *a, **k)

class BuyAndHold1x:
    def __init__(self, action): self.action = action
    def predict(self, obs): return self.action, None

def make_env(preds):
    return RLTradingEnv(price_series=env_price, price_sampling_rate_minutes=60, predictor_instances=preds,
                        product_set=products, precalculate_predictor_observations=True, verbose=False, **ENV_KW)

def mp_agent(env, **kw):
    return dict(observation_types=env.observation_types, observation_horizons_minute=env.observation_horizons_minutes,
                n_leverage_categories=len(env.leverage_categories), abs_potential_threshold_steps=THRESH,
                include_open_leverage_category=env.include_open_leverage_category,
                potential_treshold_horizon_days=env.potential_horizon_days, **kw)

results, resolved = {}, {}
def run(name, env, agent, align=False):
    obs, _ = env.reset(); start_ts = env.current_step_timestamp
    if align: agent.align_to(env.current_step_timestamp)
    pol, bench, stats = env.run_env_backtest(agent, reset_environment=False, plot_results=False,
                                             print_statistics=False, track_portfolio_exposure_every=10**9)
    results[name] = pol; results['_index_hodl'] = bench
    resolved[name] = dict(env_start=str(start_ts),
                          predictors=[pr.name for pr in env.predictor_instances],
                          horizons_min=[h for h in env.observation_horizons_minutes if h is not None],
                          env_kwargs={k: getattr(env, k, None) if not k.startswith('leverage') else list(env.leverage_categories)
                                      for k in ENV_KW}, commission=env.commission_rate,
                          starting_cash=env.starting_cash, potential_horizon_days=env.potential_horizon_days,
                          agent=type(agent).__name__,
                          agent_kwargs={k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(agent).items()
                                        if k in ('abs_potential_threshold_steps', 'potential_treshold_horizon_days',
                                                 'weighting_scheme', 'signal_smoothing_halflife_days',
                                                 'min_holding_days', 'short_window_days', 'long_window_days',
                                                 'n_moving_averages', 'daily_prediction_hour', 'action')},
                          first_epoch=str(pol.index[0]), last_epoch=str(pol.index[-1]), n_epochs=len(pol))
    print(name, json.dumps(resolved[name], default=str), flush=True)

A_preds = [replay[p] for p in PROD_SET]; ALL = [replay[p] for p in PRESETS]
envA = make_env(A_preds); run('A_prod_equal', envA, MultiProductAgent(**mp_agent(envA, weighting_scheme='equal')))
envB = make_env(ALL); run('B_all7_equal', envB, MultiProductAgent(**mp_agent(envB, weighting_scheme='equal')))
envC = make_env(ALL); agC = ScheduledWeightAgent(envC, W, PRESETS, **mp_agent(envC)); agC.weight_log = []
run('C_all7_minvar', envC, agC)
used = pd.DataFrame(agC.weight_log, columns=['ts', 'cutoff'])
assert (used.cutoff <= used.ts).all(); print('C weight vectors used:', used.cutoff.value_counts().sort_index().to_dict())
envD = make_env(A_preds)
buy_long_1x = [k for k, v in envD.action_enum_dict.items() if v == 'Buy long 1.0x - 2.0x'][0]
bh = BuyAndHold1x(buy_long_1x); run('D1_buyhold_1x', envD, bh)
envM = make_env([replay['c1']])
run('D2_MA_default', envM, MovingAverageAgent(price_series=env_price, daily_prediction_hour=16,
                                             n_leverage_categories=len(envM.leverage_categories),
                                             include_open_leverage_category=False,
                                             abs_potential_threshold_steps=THRESH), align=True)

R = pd.DataFrame(results)
R.to_csv(OUTDIR / 'monthly_policy_returns.csv')
json.dump(dict(resolved=resolved, walk_forward=wf_meta, thresholds=THRESH, eval_start=str(EVAL_START),
               eval_end=str(EVAL_END), product_generations=gen_ts, n_products=len(products.ko_certificates),
               price_series=dict(source='dm.env_interp_prices (price_source=dukascopy_index, SQL store)',
                                 n=len(env_price), start=str(env_price.index[0]), end=str(env_price.index[-1]),
                                 last=float(env_price.iloc[-1]))),
          open(OUTDIR / 'resolved_config.json', 'w'), indent=1, default=str)
print(R.describe().T)
