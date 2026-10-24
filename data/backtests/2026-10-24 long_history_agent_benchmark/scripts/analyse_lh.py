"""Scores the long-history benchmark from backtest_lh.py's per-step records (../PREREGISTRATION.md).

Usage: python analyse_lh.py [results_dir]     -> writes RESULTS.txt + analysis.json next to the results dir

Conventions (fixed here, before any real run was scored):
- Monthly return = month-end equity / previous month-end equity - 1, from the per-step records (every arm and
  baseline the same way). Index = the same step prices.
- Sharpe: annualised from monthly, excess over 2.78%/yr (run_env_backtest's and #63's convention); a 0% rf
  view is printed alongside, untested.
- Analytic baselines on the step price series: equity *= 1 + E_prev * r - f * max(|E_prev| - 1, 0) * dt,
  minus 0.1% x |E - E_prev| per rebalance; cash earns 0 (as in the env). D3: E = A's mean signed exposure
  over the scored steps. D5: E_t = clip(k / sigma20_t, 0, 5), sigma20 = annualised std of the last 20 step
  returns up to t; k solved by bisection so D5's monthly-return std equals A's over the scored months.
- Tests: paired circular block bootstrap over months, 20k, blocks of 3 (primary), 6 and 1 (iid).
  Delta = Sharpe(arm) - Sharpe(baseline). 'Established' = 3-month-block 95% CI excludes 0 in both seeds,
  primary setting (lowhigh barrier, 2.5% financing).
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd

RES = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / 'results'
RF_PA = .0278; RF_M = (1 + RF_PA) ** (1 / 12) - 1
COMM = 0.001; N_BOOT = 20000; BLOCKS = (3, 6, 1)
PRIMARY = ('lowhigh', 0.025)
SETTINGS = [('lowhigh', 0.025), ('close', 0.025), ('lowhigh', 0.0), ('lowhigh', 0.02), ('lowhigh', 0.04)]
SUBPERIODS = {'L': {'1996-2013 (cleanest)': ('1996-01', '2013-12'), '2014-end (thresholds selected here)': ('2014-01', None),
                    '1996-1999 (warm-up)': ('1996-01', '1999-12')}, 'S': {}}
CRISES = {'2000-03': ('2000-03', '2003-03'), '2008-09': ('2008-01', '2009-12'), '2011': ('2011-07', '2011-12'),
          '2020': ('2020-02', '2020-04')}
ENV_BASELINES = ['D1_buyhold_1x', 'D2_MA_default', 'D4_top_tier']
ARMS = {'L': ['A_prod_equal'], 'S': ['A_prod_equal', 'B_all7_equal', 'C_all7_minvar']}
out_lines, OUT_JSON = [], {}
def P(*a):
    s = ' '.join(str(x) for x in a); print(s); out_lines.append(s)


def sharpe(m, rf=RF_M):
    m = np.asarray(m); return (m.mean(axis=-1) - rf) / m.std(axis=-1, ddof=1) * np.sqrt(12)


def monthly(equity, start, end):
    me = equity.resample('ME').last()
    r = me.pct_change()
    return r.loc[start:end].dropna()


def max_dd(eq):
    return float((eq / eq.cummax() - 1).min())


def analytic(price, E, f):
    """E: pd.Series of target exposure per step (applied from that step to the next)."""
    r = price.pct_change().fillna(0.0).to_numpy()
    dt = np.r_[0, np.diff(price.index.values).astype('timedelta64[s]').astype(float) / (365.25 * 86400)]
    e = E.to_numpy(); eq = np.empty(len(r)); v = 1.0; prev = 0.0
    for i in range(len(r)):
        v *= 1 + prev * r[i] - f * max(abs(prev) - 1, 0) * dt[i]
        v *= 1 - COMM * abs(e[i] - prev); prev = e[i]; eq[i] = v
    return pd.Series(eq, index=price.index)


def block_boot(a, b, block, rng):
    n = len(a); nb = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(N_BOOT, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(N_BOOT, -1)[:, :n] % n
    d = sharpe(a[idx]) - sharpe(b[idx])
    return dict(delta=float(sharpe(a) - sharpe(b)), lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)),
                p_le0=float((d <= 0).mean()))


def load(seg, seed, barrier, fin):
    d = RES / f'{seg}_seed{seed}_{barrier}_f{fin:.3f}'
    if not (d / 'resolved_config.json').exists(): return None
    meta = json.load(open(d / 'resolved_config.json'))
    recs = {p.stem: pd.read_csv(p, index_col=0, parse_dates=True) for p in d.glob('*.csv') if p.stem not in ('A_collapse_flags', 'step_prices')}
    flags = pd.read_csv(d / 'A_collapse_flags.csv', index_col=0, parse_dates=True)
    return meta, recs, flags


def evaluate(seg, seed, barrier, fin):
    got = load(seg, seed, barrier, fin)
    if got is None: return None
    meta, recs, flags = got
    start, end = pd.Timestamp(meta['score_start']), pd.Timestamp(meta['eval_end'])
    A = recs['A_prod_equal']; price = A['price']
    for k, r in recs.items():
        assert r.index.equals(A.index), f'{k}: step grid differs from A'
    sc = (A.index >= start) & (A.index <= end)
    eqs = {k: r['total'] for k, r in recs.items()}
    eqs['index_1x_nocost'] = price
    eA = A['exposure']; E3 = float(eA[sc].mean())
    eqs['D3_const_exposure'] = analytic(price, pd.Series(E3, index=price.index), fin)
    hist = pd.read_csv(RES / f'{seg}_seed{seed}_{barrier}_f{fin:.3f}' / 'step_prices.csv', index_col=0, parse_dates=True)['price']
    assert hist.reindex(price.index).sub(price).abs().max() < 1e-6, 'step price history disagrees with the records'
    sig = (hist.pct_change().rolling(20).std() * np.sqrt(252)).reindex(price.index)   # one step per session in both segments
    assert sig.loc[start:].notna().all()
    target = monthly(eqs['A_prod_equal'], start, end).std()
    def d5(k): return analytic(price, (k / sig).clip(0, 5).fillna(0.0), fin)
    lo_k, hi_k = 1e-4, 5.0
    if monthly(d5(hi_k), start, end).std() < target: k = hi_k; capped = True
    else:
        capped = False
        for _ in range(50):
            k = (lo_k + hi_k) / 2
            if monthly(d5(k), start, end).std() < target: lo_k = k
            else: hi_k = k
    eqs['D5_vol_target'] = d5(k); E5 = (k / sig).clip(0, 5).fillna(0.0)
    M = pd.DataFrame({k: monthly(v, start, end) for k, v in eqs.items()})
    assert not M.isna().any().any(), M.isna().sum()
    expo = {a: recs[a]['exposure'][sc] for a in ARMS[seg] + ENV_BASELINES}
    expo['D3_const_exposure'] = pd.Series(E3, index=A.index[sc]); expo['D5_vol_target'] = E5[sc]
    top_tier = {a: float(recs[a]['action'][sc].str.contains('4.0x - 5.0x').mean()) for a in ARMS[seg] + ENV_BASELINES}
    stats = {}
    for c in M.columns:
        m = M[c]; x = M['index_1x_nocost']
        beta, alpha = np.polyfit(x, m, 1); resid = m - (alpha + beta * x)
        se_a = resid.std(ddof=2) * np.sqrt(1 / len(m) + x.mean() ** 2 / ((x - x.mean()) ** 2).sum())
        eq = eqs[c][sc]
        stats[c] = dict(sharpe=float(sharpe(m)), sharpe_rf0=float(sharpe(m, 0.0)), ann_ret=float((1 + m).prod() ** (12 / len(m)) - 1),
                        ann_vol=float(m.std() * np.sqrt(12)), beta=float(beta), alpha_t=float(alpha / se_a), max_dd=max_dd(eq),
                        n_ko=int(recs[c]['new_ko'][sc].sum()) if c in recs else 0)
        if c in expo:
            e = expo[c]; stats[c].update(expo_mean=float(e.mean()), expo_median=float(e.median()), expo_max=float(e.max()),
                                         expo_min=float(e.min()), top_tier_action_share=top_tier.get(c), expo_ge4_share=float((e >= 4).mean()))
    rng = np.random.default_rng(1234 + seed)
    tests = {}
    for arm in ARMS[seg]:
        for b in ENV_BASELINES + ['D3_const_exposure', 'D5_vol_target']:
            tests[f'{arm} - {b}'] = {f'block{bl}': block_boot(M[arm].to_numpy(), M[b].to_numpy(), bl, rng) for bl in BLOCKS}
    sub = {}
    for name, (s0, s1) in SUBPERIODS[seg].items():
        Ms = M.loc[s0:s1] if s1 else M.loc[s0:]
        sub[name] = dict(n_months=len(Ms), sharpe={c: float(sharpe(Ms[c])) for c in Ms.columns},
                         tests={f'A_prod_equal - {b}': block_boot(Ms['A_prod_equal'].to_numpy(), Ms[b].to_numpy(), 3, rng)
                                for b in ENV_BASELINES + ['D3_const_exposure', 'D5_vol_target']})
    crisis = {}
    for name, (s0, s1) in CRISES.items():
        if pd.Timestamp(s0) < start: continue
        w = (A.index >= pd.Timestamp(s0)) & (A.index <= pd.Timestamp(s1) + pd.offsets.MonthEnd(0) + pd.Timedelta(hours=23))
        if not w.any(): continue
        crisis[name] = {c: dict(ret=float((1 + M[c].loc[s0:s1]).prod() - 1), max_dd=max_dd(eqs[c][w]),
                                n_ko=int(recs[c]['new_ko'][w].sum()) if c in recs else 0) for c in M.columns}
    # collapse (trading-chief request 1) and the descriptive non-collapsed sub-analysis (NOT pre-registered)
    fl = flags[sc]; share = fl.mean(axis=1)
    yearly = pd.DataFrame({'collapsed_share': share.groupby(share.index.year).mean(),
                           'avg_potential_std': A['avg_potential'][sc].groupby(A.index[sc].year).std()})
    month_share = share.resample('ME').mean(); month_share.index = month_share.index.to_period('M')
    Mp = M.copy(); Mp.index = Mp.index.to_period('M')
    low = month_share[month_share <= 0.4].index.intersection(Mp.index)
    collapse = dict(mean_share=float(share.mean()), share_all5=float((share == 1).mean()), share_le2=float((share <= 0.4).mean()),
                    per_preset=fl.mean().to_dict(), yearly=yearly.round(4).to_dict(orient='index'),
                    potential_std_overall=float(A['avg_potential'][sc].std()),
                    noncollapsed_months_descriptive=dict(n_months=len(low), sharpe={c: float(sharpe(Mp.loc[low, c])) for c in
                                                         ['A_prod_equal', 'D3_const_exposure', 'D5_vol_target', 'D1_buyhold_1x']}
                                                         if len(low) > 2 else None))
    return dict(meta=dict(score_start=str(start), eval_end=str(end), n_months=len(M), first_month=str(M.index[0]),
                          last_month=str(M.index[-1]), D3_E=E3, D5_k=float(k), D5_capped=capped, lookup_lag=meta['lookup_lag_sessions']),
                stats=stats, tests=tests, subperiods=sub, crisis=crisis, collapse=collapse, monthly=M)


def fmt_ci(t): return f"{t['delta']:+.3f} [{t['lo']:+.3f}, {t['hi']:+.3f}]"


for seg in ('L', 'S'):
    P(f'\n=============== Segment {seg} ===============')
    R = {(s, b, f): evaluate(seg, s, b, f) for s in (0, 1) for (b, f) in SETTINGS}
    R = {k: v for k, v in R.items() if v is not None}
    if not R: P('no results'); continue
    OUT_JSON[seg] = {f'seed{k[0]}_{k[1]}_f{k[2]}': {kk: vv for kk, vv in v.items() if kk != 'monthly'} for k, v in R.items()}
    for (s, b, f), v in R.items():
        v['monthly'].to_csv(RES / f'monthly_{seg}_seed{s}_{b}_f{f:.3f}.csv')
    for s in (0, 1):
        v = R.get((s, *PRIMARY))
        if v is None: continue
        m = v['meta']
        P(f"\n--- {seg} seed{s} PRIMARY (lowhigh KO, 2.5% financing): {m['first_month'][:7]}..{m['last_month'][:7]}, "
          f"{m['n_months']} months; D3 E={m['D3_E']:.2f}; D5 k={m['D5_k']:.3f}{' (CAPPED)' if m['D5_capped'] else ''}; "
          f"lookup lag (sessions) {m['lookup_lag']}")
        P(f"{'arm':22s} {'Sharpe':>7s} {'(rf0)':>6s} {'ann.ret':>8s} {'vol':>6s} {'beta':>5s} {'alpha_t':>7s} {'maxDD':>7s} {'KO':>4s} "
          f"{'E mean':>6s} {'E med':>6s} {'E max':>6s} {'E min':>6s} {'top-tier':>8s} {'E>=4':>5s}")
        for c, st in v['stats'].items():
            ex = (f"{st['expo_mean']:6.2f} {st['expo_median']:6.2f} {st['expo_max']:6.2f} {st['expo_min']:6.2f} "
                  f"{(st['top_tier_action_share'] if st['top_tier_action_share'] is not None else float('nan')):8.2f} {st['expo_ge4_share']:5.2f}") if 'expo_mean' in st else ''
            P(f"{c:22s} {st['sharpe']:7.3f} {st['sharpe_rf0']:6.3f} {st['ann_ret']:8.3f} {st['ann_vol']:6.3f} {st['beta']:5.2f} "
              f"{st['alpha_t']:7.2f} {st['max_dd']:7.3f} {st['n_ko']:4d} {ex}")
        P('ΔSharpe, paired bootstrap (3-month blocks primary | 6-month | iid):')
        for name, t in v['tests'].items():
            P(f"  {name:40s} {fmt_ci(t['block3'])}  | {fmt_ci(t['block6'])} | {fmt_ci(t['block1'])}")
        for name, sp in v['subperiods'].items():
            P(f"  sub-period {name} ({sp['n_months']} m): Sharpe " + ', '.join(f'{c}={x:.2f}' for c, x in sp['sharpe'].items()))
            for tn, t in sp['tests'].items(): P(f"      {tn:40s} {fmt_ci(t)}")
        if v['crisis']:
            P('  crisis table (return / maxDD / KOs):')
            for cn, cc in v['crisis'].items():
                P(f"    {cn:8s} " + ' | '.join(f"{c[:12]} {x['ret']:+.2f}/{x['max_dd']:.2f}/{x['n_ko']}" for c, x in cc.items()))
        co = v['collapse']
        P(f"  collapse in arm A's ensemble (per step, fold pred_std_ratio<0.1): mean share {co['mean_share']:.2f}; "
          f"all 5 collapsed {co['share_all5']:.2f} of steps; <=2 of 5 collapsed {co['share_le2']:.2f}; per preset "
          + ', '.join(f'{p}={x:.2f}' for p, x in co['per_preset'].items()) + f"; avg-potential std {co['potential_std_overall']:.4f}")
        P('  by year (collapsed share, avg-potential std): ' + '; '.join(f"{y}: {d['collapsed_share']:.2f}/{d['avg_potential_std']:.4f}"
                                                                       for y, d in co['yearly'].items()))
        nc = co['noncollapsed_months_descriptive']
        P(f"  DESCRIPTIVE, NOT PRE-REGISTERED: months with <=2 of 5 collapsed (n={nc['n_months'] if nc else 0}): "
          + (', '.join(f'{c}={x:.2f}' for c, x in nc['sharpe'].items()) if nc and nc.get('sharpe') else 'too few months'))
    P(f'\n--- {seg}: sensitivities, ΔSharpe A - baseline, 3-month blocks (seed0 | seed1) ---')
    for (b, f) in SETTINGS:
        rows = []
        for base in ENV_BASELINES + ['D3_const_exposure', 'D5_vol_target']:
            cells = [fmt_ci(R[(s, b, f)]['tests'][f'A_prod_equal - {base}']['block3']) if (s, b, f) in R else 'n/a' for s in (0, 1)]
            rows.append(f"    {base:20s} {cells[0]} | {cells[1]}")
        tag = ' (PRIMARY)' if (b, f) == PRIMARY else (' (#63-comparable)' if (b, f) == ('lowhigh', 0.02) else '')
        P(f"  {b} KO, financing {f:.1%}{tag}:"); [P(r) for r in rows]
    est = {}
    for arm in ARMS[seg]:
        for base in ENV_BASELINES + ['D3_const_exposure', 'D5_vol_target']:
            ts = [R[(s, *PRIMARY)]['tests'][f'{arm} - {base}']['block3'] for s in (0, 1) if (s, *PRIMARY) in R]
            if len(ts) == 2:
                est[f'{arm} - {base}'] = ('ESTABLISHED +' if all(t['lo'] > 0 for t in ts) else
                                          'ESTABLISHED -' if all(t['hi'] < 0 for t in ts) else 'not established')
    P(f'\n--- {seg}: verdicts (primary setting, 3-month-block CI excludes 0 in both seeds) ---')
    for k, v in est.items(): P(f'  {k:40s} {v}')
    OUT_JSON[seg]['verdicts'] = est

(RES / 'RESULTS.txt').write_text('\n'.join(out_lines) + '\n')
json.dump(OUT_JSON, open(RES / 'analysis.json', 'w'), indent=1, default=str)
