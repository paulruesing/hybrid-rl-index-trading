"""Env backtests for the long-history agent benchmark (../PREREGISTRATION.md, 9b4ee91 + amendments).

Usage: python backtest_lh.py <L|S> <seed> <lowhigh|close> <financing_pa> [--nested]
--nested (amendment 2, after #72): read the nested-selection walk-forwards (wf_nested_control.py) and write to
results_nested/. Without it: the original, label-leaking walk-forwards and results/ (kept for the record).
Primary setting: lowhigh 0.025. Sensitivities: close 0.025; lowhigh 0.0 / 0.02 (#63-comparable) / 0.04.

Runs the env-based arms and baselines of one segment for one seed and one product setting, and writes a
per-step record per arm (equity, own-computed signed exposure, KO events, ensemble potential, step price).
Monthly returns, the analytic baselines D3/D5 and all tests are computed in analyse_lh.py from these
records, so every arm is scored on the same month-end-to-month-end convention (run_env_backtest's own
monthly series drops the step between months and rescales by duration, so it is not used).
  L: daily env (close(D) stamped D 16:00, SR 1440), arm A + D1, D2, D4. Scored 1996-01 .. last full month
     before the earliest replay coverage end.
  S: hourly env (#63's env_interp_prices), arms A, B, C + D1, D2, D4. Scored 2020-11 .. 2026-07.
"""
import sys, json, pickle, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from products_lh import build_product_set
from src.pipeline.preprocessing import StockPriceDataManager
from src.pipeline.predictors import ReplayPredictor
from src.pipeline.evaluation import stitch_fold_predictions
from src.pipeline.rl_environments import RLTradingEnv
from src.pipeline.rl_agents import MultiProductAgent, MovingAverageAgent
from src.pipeline.forecast_combination import combine_forecasts
from src.utils import file_management as filemgmt

SEG, SEED, BARRIER, FIN = sys.argv[1], int(sys.argv[2]), sys.argv[3], float(sys.argv[4])
assert SEG in ('L', 'S') and BARRIER in ('lowhigh', 'close')
DATA = ROOT / 'data'
NESTED = '--nested' in sys.argv
WF = DATA / 'research_models' / '2026-10-24_long_history_benchmark' / ('nested_control' if NESTED else '')
# --cap X (2026-10-25 exposure-cap test, its PREREGISTRATION.md): max_direction_exposure=X on A/B/C and D4; D1 and
# D2 (MA) stay uncapped as legacy references. Requires --nested; output under that test's own folder.
CAP = float(sys.argv[sys.argv.index('--cap') + 1]) if '--cap' in sys.argv else None
assert CAP is None or (NESTED and CAP > 0), '--cap needs --nested and a positive cap'
_RUN = f'{SEG}_seed{SEED}_{BARRIER}_f{FIN:.3f}'
OUT = (HERE.parent / ('results_nested' if NESTED else 'results') / _RUN if CAP is None else
       ROOT / 'data' / 'backtests' / '2026-10-25 exposure_cap' / f'results_cap{CAP:g}' / _RUN)
OUT.mkdir(parents=True, exist_ok=True)
PRESETS = ['b1', 'b2', 'c1', 'c2', 'd1', 'd2', 'd3']
PROD_SET = ['c1', 'c2', 'd1', 'd2', 'd3']
GEOM = {'b1': (60, 16, True, 42, 14), 'b2': (60, 16, True, 70, 14), 'c1': (840, 16, True, 15, 3),   # as #63 / production
        'c2': (840, 16, True, 40, 5), 'd1': (4200, 16, True, 16, 2), 'd2': (4200, 16, True, 24, 3),
        'd3': (4200, 16, True, 48, 6)}

cfg = filemgmt.TxtConfig(ROOT / 'input' / 'env_configuration.txt')
THRESH = tuple(cfg.get_as_type('potential_steps', 'float_list'))
assert THRESH == (.0025, .0075, .015), THRESH
assert cfg.get_as_type('predictors_to_include', 'list') == PROD_SET
ENV_KW = dict(trading_quantity_per_leverage_factor=2.5, sell_opposite_direction_if_no_cash=True,
              sell_all_opposite_products_if_no_cash=True, include_open_leverage_category=False,
              leverage_categories=(1.0, 2.0, 3.0, 4.0, 5.0))   # verbatim src/workflow.py, as #63

dm = StockPriceDataManager(ticker_symbol='DAX', download_dir=DATA / 'minutely_price_downloads',
                           interpolated_files_dir=DATA / 'interpolated_prices_dax', alpha_vantage_api_key='UNUSED',
                           env_sampling_rate_minutes=60, price_source='dukascopy_index', is_etf_price_data=False,
                           manual_operating_h_tuple=(9, 18), intraday_download_dir=DATA / 'intraday_price_downloads_dax',
                           daily_download_dir=DATA / 'daily_price_downloads_dax', cd_price_definition='asof_daily_close',
                           use_sql_price_store=True)


def first_on_or_after(idx, ts, hour=None):
    c = idx[(idx >= ts) & ((idx.hour == hour) if hour is not None else True)]
    return c[0] if len(c) else None


# ---------------- segment data ----------------
if SEG == 'L':
    f = dm.daily_price_frame
    st = lambda s: s.set_axis(s.index + pd.Timedelta(hours=16)).astype(float)
    px_full, lo, hi = st(f['Close']), st(f['Low']), st(f['High'])
    lo, hi = lo.where(lo > 0), hi.where(hi > 0)            # close-only before 1994: fall back to close in the product
    SR_ENV = 1440
    SCORE_START = pd.Timestamp('1996-01-01')
    GEN_FROM = (1994, 7)    # env price must reach back >= d3's 48-week window before scoring (calendar-window path)
    arm_presets = {'A_prod_equal': PROD_SET}
else:
    px_full = dm.env_interp_prices.astype(float)
    arch = dm._dukascopy_archive_frame()
    # adverse extreme between steps t-1 and t: the previous archive bar's Low/High plus the price at t itself
    prev_lo = arch['low'].reindex(px_full.index).shift(1); prev_hi = arch['high'].reindex(px_full.index).shift(1)
    lo, hi = np.fmin(prev_lo, px_full), np.fmax(prev_hi, px_full)
    SR_ENV = 60
    SCORE_START = pd.Timestamp('2020-11-01')
    GEN_FROM = (2019, 7)
    arm_presets = {'A_prod_equal': PROD_SET, 'B_all7_equal': PRESETS, 'C_all7_minvar': PRESETS}

# ---------------- stitched walk-forward replays ----------------
REPLAY_START = SCORE_START - pd.Timedelta(days=12)   # #63: 2020-10-20 for a 2020-11-01 start
needed = sorted({p for v in arm_presets.values() for p in v})
replay, err_frames, wf_meta, fold_collapse = {}, {}, {}, {}
for p in needed:
    res = pickle.load(open(WF / f'wf_{p}_seed{SEED}.pkl', 'rb'))
    meta = json.load(open(WF / f'wf_{p}_seed{SEED}.json')); wf_meta[p] = {k: v for k, v in meta.items() if k != 'folds'}
    assert meta['resolved_config']['input_representation'] == 'returns' and meta['resolved_config']['dropout'] == 0.0
    if NESTED: assert len(meta.get('nested_selection', [])) >= meta['n_folds'], f'{p}: not a nested-selection walk-forward'
    stitched = stitch_fold_predictions(res)
    sr, hour, before, rw, fh = GEOM[p]
    assert (rw, fh) == (meta['resolved_config']['rolling_window_size'], meta['resolved_config']['forecast_horizon']), p
    # as #63: the replay (and so the env) starts at the last as-of row <= REPLAY_START, ~12 days before scoring
    replay[p] = ReplayPredictor(name=f'WF_{p}', potential_series=stitched.loc[stitched.index[stitched.index <= REPLAY_START].max():],
                                rolling_window_size=rw, sampling_rate_minutes=sr,
                                forecast_horizon=fh, daily_prediction_hour=hour, predict_before_daily_prediction_hour=before)
    dates = pd.to_datetime(np.concatenate([r.dates_val for r in res]))
    pred = np.concatenate([r.predictions_val[:, -1] for r in res]); targ = np.concatenate([r.targets_val[:, -1] for r in res])
    buf = {'b': pd.Timedelta(days=6), 'c': pd.Timedelta(days=2 * fh + 4), 'd': pd.Timedelta(days=7 * fh + 7)}[p[0]]
    err_frames[p] = pd.DataFrame({'err': pred - targ, 'resolved_by': dates + buf}, index=dates)
    # fold-level collapse flag, keyed by each fold's first as-of date (for the per-date collapse share)
    fold_collapse[p] = pd.Series([bool(r.collapsed) for r in res],
                                 index=pd.DatetimeIndex([pd.to_datetime(r.dates_val).min() for r in res]))

MIN_COV = min(replay[p].coverage_end for p in needed)
if SEG == 'L':
    EVAL_END = MIN_COV.to_period('M').to_timestamp() - pd.Timedelta(minutes=1)
else:
    EVAL_END = pd.Timestamp('2026-08-01') - pd.Timedelta(minutes=1)     # pre-registered: #63's window, to 2026-07
    assert EVAL_END < MIN_COV
gen_ts = [first_on_or_after(px_full.index, pd.Timestamp(y, m, 1), 16) for y in range(GEN_FROM[0], 2027) for m in (1, 7)
          if (y, m) >= GEN_FROM]
gen_ts = [g for g in gen_ts if g is not None and g <= EVAL_END]
px_prod = px_full.loc[:EVAL_END]
env_price = px_full.loc[gen_ts[0]:EVAL_END]
products = build_product_set(px_prod, lo.loc[:EVAL_END], hi.loc[:EVAL_END], gen_ts, financing_pa=FIN, barrier=BARRIER)
print(f'{SEG} seed{SEED} {BARRIER} f={FIN}: env {env_price.index[0]}..{env_price.index[-1]} n={len(env_price)}; '
      f'{len(gen_ts)} generations; coverage_end {({p: str(replay[p].coverage_end) for p in needed})}', flush=True)
KO = {k.isin: k.is_ko_series for k in products.ko_certificates}
LEV = {k.isin: k.leverage_series for k in products.ko_certificates}
SIGN = {k.isin: (1.0 if k.direction == 'long' else -1.0) for k in products.ko_certificates}


class RecordingEnv(RLTradingEnv):
    """Records, after every step: equity, signed exposure (own computation, KO'd legs = 0), new KO events.
    Capped runs also record each direction's exposure as the env sees it at the START of the step, before its
    trim: drift and barrier gaps between steps show up there; the post-action exposure is bounded by construction."""
    def reset(self, *a, **k):
        out = super().reset(*a, **k); self.rec, self._prev_held, self._ko_counted = [], set(), set()
        self._pre = {}; return out

    def _trim_direction_exposure(self, direction, *a, **k):
        before = self.direction_exposure(direction)
        n_before = int((self.shares_per_product != 0).sum())
        out = super()._trim_direction_exposure(direction, *a, **k)
        self._pre[direction] = (before, self.direction_exposure(direction),
                                bool(before > self.max_direction_exposure * (1 + self.exposure_trim_tolerance)))
        return out

    def step(self, action, *a, **k):
        obs, r, done, trunc, info = super().step(action, *a, **k)
        if not (done or trunc):
            ts = self.current_step_timestamp; bal = float(self.current_balance)
            held = self.shares_per_product[self.shares_per_product != 0]
            expo, new_ko = 0.0, 0
            for isin, sh in held.items():
                lev = LEV[isin].get(ts, 0.0); price = self.product_set.price_frame.at[ts, isin]
                v = sh * price * (lev if np.isfinite(lev) else 0.0) * SIGN[isin]
                expo += 0.0 if not np.isfinite(v) else v
            for isin in self._prev_held | set(held.index):
                if isin not in self._ko_counted and bool(KO[isin].get(ts, False)):
                    self._ko_counted.add(isin); new_ko += isin in self._prev_held or isin in held.index
            self._prev_held = set(held.index)
            row = dict(ts=ts, total=bal, exposure=expo / bal if bal else 0.0, new_ko=new_ko,
                       action=info['Action'], price=float(self.price_series.loc[ts]),
                       avg_potential=info.get(f'Avg. Expected Potential / {self.potential_horizon_days}d'))
            if self.max_direction_exposure is not None:
                for d in ('long', 'short'):
                    pre, post_trim, trimmed = self._pre.get(d, (np.nan, np.nan, False))
                    row.update({f'pre_trim_{d}': pre, f'post_trim_{d}': post_trim, f'trimmed_{d}': trimmed,
                                f'post_action_{d}': self.direction_exposure(d)})
                self._pre = {}
            self.rec.append(row)
        return obs, r, done, trunc, info


def make_env(preds, capped=True):
    cap_kw = dict(max_direction_exposure=CAP, exposure_trim_tolerance=0.25) if (CAP is not None and capped) else {}
    env = RecordingEnv(price_series=env_price, price_sampling_rate_minutes=SR_ENV, predictor_instances=preds,
                       product_set=products, precalculate_predictor_observations=True, verbose=False, **ENV_KW, **cap_kw)
    assert env.max_direction_exposure == cap_kw.get('max_direction_exposure'), 'cap not applied'
    return env


def mp_kwargs(env, **kw):
    return dict(observation_types=env.observation_types, observation_horizons_minute=env.observation_horizons_minutes,
                n_leverage_categories=len(env.leverage_categories), abs_potential_threshold_steps=THRESH,
                include_open_leverage_category=env.include_open_leverage_category,
                potential_treshold_horizon_days=env.potential_horizon_days, **kw)


class Repeat:
    def __init__(self, action): self.action = action
    def predict(self, obs): return self.action, None


class ScheduledWeightAgent(MultiProductAgent):
    """#63's arm C: explicit weights switched by env timestamp, each estimated on errors resolved before its cutoff."""
    def __init__(self, env, schedule, names, **kw):
        self._env, self._sched, self._names, self.weight_log = env, schedule, names, []
        super().__init__(weighting_scheme='explicit', predictor_weights=schedule.iloc[0][names].values, **kw)
    def get_decision(self, potential_estimates, *a, **k):
        ts = self._env.current_step_timestamp; row = self._sched.loc[:ts]
        assert len(row), f'no weight vector estimated before {ts}'
        self._predictor_weights = row.iloc[-1][self._names].values.astype(float)
        self.weight_log.append((ts, row.index[-1]))
        return super().get_decision(potential_estimates, *a, **k)


resolved, lookup_lag = {}, {}
def run(name, env, agent, align=False):
    t0 = time.time()
    env.reset(); start_ts = env.current_step_timestamp
    if align: agent.align_to(start_ts)
    env.run_env_backtest(agent, reset_environment=False, plot_results=False, print_statistics=False,
                         track_portfolio_exposure_every=10 ** 9)
    rec = pd.DataFrame(env.rec).set_index('ts'); rec.to_csv(OUT / f'{name}.csv')
    resolved[name] = dict(env_start=str(start_ts), first=str(rec.index[0]), last=str(rec.index[-1]), n_steps=len(rec),
                          predictors=[p.name for p in env.predictor_instances], agent=type(agent).__name__,
                          commission=env.commission_rate, starting_cash=env.starting_cash,
                          potential_horizon_days=env.potential_horizon_days, n_ko=int(rec.new_ko.sum()),
                          max_direction_exposure=env.max_direction_exposure,
                          exposure_trim_tolerance=env.exposure_trim_tolerance if env.max_direction_exposure else None,
                          runtime_s=round(time.time() - t0))
    assert rec.index[0] < SCORE_START, f'{name}: env started {rec.index[0]}, after the first scored month'
    print(name, json.dumps(resolved[name]), flush=True)
    return rec


# ---------------- arms ----------------
recA = None
for arm, ps in arm_presets.items():
    env = make_env([replay[p] for p in ps])
    if arm == 'C_all7_minvar':
        grid = pd.DatetimeIndex([t for t in env.step_timestamp_list if t is not None])
        cut0 = min(replay[p].coverage_start for p in PRESETS)   # first vector: errors resolved before the env's first step
        cutoffs = [cut0] + [pd.Timestamp(f'{y}-11-01') for y in range(2021, 2026)]
        rows, wmeta = [], []
        H_DAYS = {p: GEOM[p][4] * GEOM[p][0] / 1440 for p in PRESETS}
        for cut in cutoffs:
            errs = {}
            for p in PRESETS:
                fr = err_frames[p]; fr = fr[fr.resolved_by < cut]
                g = grid[(grid >= fr.index.min()) & (grid < cut)]
                errs[p] = fr['err'].asof(g).dropna()
            o = combine_forecasts(errs, H_DAYS, reference_horizon_days=90, scaling='sqrt')
            rows.append(pd.Series(o['weights'], name=cut))
            wmeta.append(dict(cutoff=str(cut), n_samples=o['n_samples'], shrinkage=o['shrinkage'], weights=o['weights']))
        W = pd.DataFrame(rows)[PRESETS]; print('min-var weights:\n', W.round(3), flush=True)
        json.dump(wmeta, open(OUT / 'minvar_weights.json', 'w'), indent=1, default=float)
        ag = ScheduledWeightAgent(env, W, PRESETS, **mp_kwargs(env))
        run(arm, env, ag)
        used = pd.DataFrame(ag.weight_log, columns=['ts', 'cutoff']); assert (used.cutoff <= used.ts).all()
    else:
        rec = run(arm, env, MultiProductAgent(**mp_kwargs(env, weighting_scheme='equal')))
        if arm == 'A_prod_equal':
            recA = rec
            # per step: the as-of row each replay is looked up at (its session lag vs the step date; the row
            # itself holds close(row date - 1)), and whether that row's fold collapsed (pred_std_ratio < 0.1)
            flags = {}
            for p in PROD_SET:
                keys = pd.DatetimeIndex([env.get_predictor_input(replay[p], custom_timestamp=t).index[-1] for t in rec.index])
                lag = pd.Series([np.busday_count(k.date(), t.date()) for k, t in zip(keys, rec.index)])
                lookup_lag[p] = {int(k): int(v) for k, v in lag.value_counts().sort_index().items()}
                flags[p] = fold_collapse[p].astype(float).asof(keys).to_numpy()
            pd.DataFrame(flags, index=rec.index).to_csv(OUT / 'A_collapse_flags.csv')

envD = make_env([replay['c1']], capped=False)
lab = {v: k for k, v in envD.action_enum_dict.items()}
run('D1_buyhold_1x', envD, Repeat(lab['Buy long 1.0x - 2.0x']))
run('D4_top_tier', make_env([replay['c1']]), Repeat(lab['Buy long 4.0x - 5.0x']))
envM = make_env([replay['c1']], capped=False)
run('D2_MA_default', envM, MovingAverageAgent(price_series=env_price, daily_prediction_hour=16,
                                              n_leverage_categories=len(envM.leverage_categories),
                                              include_open_leverage_category=False, abs_potential_threshold_steps=THRESH),
    align=True)

# step-hour price history over the whole env range (D5's trailing vol needs history before the first recorded step)
env_price[env_price.index.hour == 16].rename('price').to_csv(OUT / 'step_prices.csv')
assert all(resolved[a]['max_direction_exposure'] == (None if a in ('D1_buyhold_1x', 'D2_MA_default') else CAP)
           for a in resolved), {a: r['max_direction_exposure'] for a, r in resolved.items()}
json.dump(dict(segment=SEG, seed=SEED, nested_selection=NESTED, max_direction_exposure=CAP, exposure_trim_tolerance=0.25 if CAP else None,
               capped_arms=[a for a in resolved if resolved[a]['max_direction_exposure'] is not None], wf_dir=str(WF), barrier=BARRIER, financing_pa=FIN, score_start=str(SCORE_START),
               eval_end=str(EVAL_END), min_coverage_end=str(MIN_COV), generations=[str(g) for g in gen_ts],
               n_products=len(products.ko_certificates), thresholds=THRESH, env_kwargs={k: str(v) for k, v in ENV_KW.items()},
               env_sampling_rate=SR_ENV, price=dict(n=len(env_price), start=str(env_price.index[0]),
                                                    end=str(env_price.index[-1])),
               lookup_lag_sessions=lookup_lag, resolved=resolved, walk_forward=wf_meta),
          open(OUT / 'resolved_config.json', 'w'), indent=1, default=str)
print('DONE', OUT.name, flush=True)
