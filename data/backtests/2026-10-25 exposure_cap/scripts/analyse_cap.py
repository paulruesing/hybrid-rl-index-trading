"""Scores the exposure-cap test (../PREREGISTRATION.md) on top of the unchanged #73 scorer.

Usage: python analyse_cap.py

1. Runs the long-history benchmark's analyse_lh.py, unchanged, on each results_cap{X}/ dir. In those dirs A/B/C and
   D4 are capped and D1/D2 are not, so its tables give ΔSharpe A_cap - D4_cap (paired 3-month block bootstrap) and
   D3/D5 re-matched to A_cap's realised exposure/vol, using #73's conventions and verdict vocabulary.
2. Writes CAP_RESULTS.txt + cap_analysis.json, with per cell (segment x seed, primary setting unless noted):
   - safety: ruin (equity < 1% of start at any recorded step), max drawdown and its trough date, worst month,
     for each capped arm next to the legacy (uncapped, #73 results_nested) arm;
   - the cap check: max pre-trim exposure per direction (the env's own direction_exposure at the start of a step,
     before its trim) against cap * 1.25. Steps above cap * 1.5, and every KO step of a capped arm, are listed
     with the step's underlying return. They are reported, not filtered.
"""
import sys, json, subprocess
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent; BASE = HERE.parent
LH = BASE.parent / '2026-10-24 long_history_agent_benchmark'
LEGACY = LH / 'results_nested'
SCORER = LH / 'scripts' / 'analyse_lh.py'
CAPS = [1.0, 2.0, 3.0]; PRIMARY_CAP = 2.0; TOL = 0.25
PRIMARY = 'lowhigh_f0.025'
SETTINGS = ['lowhigh_f0.025', 'close_f0.025', 'lowhigh_f0.000', 'lowhigh_f0.020', 'lowhigh_f0.040']
CAPPED_ARMS = {'L': ['A_prod_equal', 'D4_top_tier'], 'S': ['A_prod_equal', 'B_all7_equal', 'C_all7_minvar', 'D4_top_tier']}
lines, OUT = [], {}
def P(*a):
    s = ' '.join(str(x) for x in a); print(s); lines.append(s)


def safety(rec, start, end):
    eq = rec['total']; r = eq / eq.iloc[0]
    dd = eq / eq.cummax() - 1
    me = eq.resample('ME').last().pct_change().loc[start:end].dropna()
    below = r[r < 0.01]
    return dict(ruined=bool(len(below)), ruin_date=str(below.index[0].date()) if len(below) else None,
                min_equity_x=float(r.min()), final_equity_x=float(r.iloc[-1]),
                max_dd=float(dd.min()), max_dd_trough=str(dd.idxmin().date()),
                max_dd_peak=str(eq.loc[:dd.idxmin()].idxmax().date()),
                worst_month=float(me.min()), worst_month_date=str(me.idxmin().to_period('M')))


def cap_check(rec, cap):
    out = {}
    for d in ('long', 'short'):
        pre = rec[f'pre_trim_{d}']
        out[f'pre_trim_max_{d}'] = float(pre.max())
        out[f'n_trims_{d}'] = int(rec[f'trimmed_{d}'].astype(bool).sum())
        out[f'post_action_max_{d}'] = float(rec[f'post_action_{d}'].max())
        out[f'n_inf_{d}'] = int(np.isinf(pre).sum())
    pmax = rec[['pre_trim_long', 'pre_trim_short']].max(axis=1)
    ret = rec['price'].pct_change()
    flag = (pmax > cap * 1.5) | (rec['new_ko'] > 0)
    out['within_tolerance'] = bool(pmax.max() <= cap * (1 + TOL) * 1.2)   # "about" cap*1.25: 20% slack on the trigger
    out['flagged_steps'] = [dict(ts=str(t), pre_trim_long=round(float(rec.at[t, 'pre_trim_long']), 3),
                                 pre_trim_short=round(float(rec.at[t, 'pre_trim_short']), 3),
                                 new_ko=int(rec.at[t, 'new_ko']), underlying_step_return=round(float(ret.at[t]), 4),
                                 action=rec.at[t, 'action']) for t in rec.index[flag]]
    return out


for cap in CAPS:
    d = BASE / f'results_cap{cap:g}'
    if not d.exists(): continue
    r = subprocess.run([sys.executable, str(SCORER), str(d)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]

for seg in ('L', 'S'):
    P(f'\n=============== Segment {seg} ===============')
    for cap in CAPS:
        settings = SETTINGS if cap == PRIMARY_CAP else [PRIMARY]
        for st in settings:
            for seed in (0, 1):
                run = f'{seg}_seed{seed}_{st}'
                dc = BASE / f'results_cap{cap:g}' / run
                if not (dc / 'resolved_config.json').exists(): P(f'  cap {cap:g} {run}: MISSING'); continue
                meta = json.load(open(dc / 'resolved_config.json'))
                assert meta['max_direction_exposure'] == cap and meta['nested_selection'], run
                for a in CAPPED_ARMS[seg]:
                    assert meta['resolved'][a]['max_direction_exposure'] == cap, (run, a)
                for a in ('D1_buyhold_1x', 'D2_MA_default'):
                    assert meta['resolved'][a]['max_direction_exposure'] is None, (run, a)
                start, end = pd.Timestamp(meta['score_start']), pd.Timestamp(meta['eval_end'])
                cell = {}
                for a in CAPPED_ARMS[seg]:
                    rc = pd.read_csv(dc / f'{a}.csv', index_col=0, parse_dates=True)
                    leg_path = LEGACY / run / f'{a}.csv'
                    rl = pd.read_csv(leg_path, index_col=0, parse_dates=True) if leg_path.exists() else None
                    cell[a] = dict(capped=safety(rc, start, end), legacy=safety(rl, start, end) if rl is not None else None,
                                   cap_check=cap_check(rc, cap))
                OUT[f'cap{cap:g}_{run}'] = cell
                tag = ' PRIMARY' if (cap == PRIMARY_CAP and st == PRIMARY) else ''
                P(f'\n--- cap {cap:g} | {run}{tag} ---')
                P(f"{'arm':16s} {'ruin':>12s} {'min eq':>7s} {'final':>7s} {'maxDD':>7s} {'trough':>11s} {'worst m':>8s} {'when':>8s} "
                  f"|| legacy: {'ruin':>12s} {'maxDD':>7s} {'worst m':>8s}")
                for a, c in cell.items():
                    s, l = c['capped'], c['legacy']
                    ls = (f"{(l['ruin_date'] or 'no'):>12s} {l['max_dd']:7.3f} {l['worst_month']:8.3f}" if l else 'n/a')
                    P(f"{a:16s} {(s['ruin_date'] or 'no'):>12s} {s['min_equity_x']:7.3f} {s['final_equity_x']:7.3f} {s['max_dd']:7.3f} "
                      f"{s['max_dd_trough']:>11s} {s['worst_month']:8.3f} {s['worst_month_date']:>8s} || legacy: {ls}")
                for a, c in cell.items():
                    k = c['cap_check']
                    P(f"  cap check {a:14s} pre-trim max L/S {k['pre_trim_max_long']:.2f}/{k['pre_trim_max_short']:.2f} "
                      f"(trigger {cap * (1 + TOL):.2f}); post-action max L/S {k['post_action_max_long']:.2f}/{k['post_action_max_short']:.2f}; "
                      f"trims L/S {k['n_trims_long']}/{k['n_trims_short']}; inf {k['n_inf_long'] + k['n_inf_short']}; "
                      f"{'OK' if k['within_tolerance'] else 'EXCEEDED'}")
                    for f in k['flagged_steps']:
                        P(f"      flagged {f['ts']}  pre-trim L/S {f['pre_trim_long']}/{f['pre_trim_short']}  KO {f['new_ko']}  "
                          f"underlying {f['underlying_step_return']:+.2%}  action {f['action']}")

P('\n=============== Primary safety outcome (cap 2, primary setting, A_prod_equal) ===============')
ruins = {c: OUT[f'cap2_{c}']['A_prod_equal'] for c in [f'{s}_seed{i}_{PRIMARY}' for s in 'LS' for i in (0, 1)] if f'cap2_{c}' in OUT}
n_ruin = sum(v['capped']['ruined'] for v in ruins.values())
dd_better = all(v['capped']['max_dd'] > v['legacy']['max_dd'] for v in ruins.values())
P(f"  ruin count: {n_ruin}/{len(ruins)}  ->  {'PASS' if n_ruin == 0 and len(ruins) == 4 else 'FAIL'} (pre-registered pass = 0/4)")
P(f"  A_cap max drawdown below legacy A in every cell: {dd_better}  "
  + '; '.join(f"{c}: {v['capped']['max_dd']:.3f} vs {v['legacy']['max_dd']:.3f}" for c, v in ruins.items()))
OUT['primary'] = dict(n_ruin=n_ruin, n_cells=len(ruins), maxdd_below_legacy_all=dd_better)

P('\nTiming and D3/D5 verdicts: see results_cap{X}/RESULTS.txt (analyse_lh.py, unchanged). There D4_top_tier is CAPPED;')
P('D1_buyhold_1x and D2_MA_default are uncapped. D3/D5 are re-matched to A_cap there.')
for cap in CAPS:
    f = BASE / f'results_cap{cap:g}' / 'analysis.json'
    if not f.exists(): continue
    j = json.load(open(f))
    for seg in ('L', 'S'):
        v = j.get(seg, {}).get('verdicts', {})
        P(f"  cap {cap:g} {seg}: " + '; '.join(f'{k}: {x}' for k, x in v.items() if k.startswith('A_prod_equal')))
(BASE / 'CAP_RESULTS.txt').write_text('\n'.join(lines) + '\n')
json.dump(OUT, open(BASE / 'cap_analysis.json', 'w'), indent=1, default=str)
