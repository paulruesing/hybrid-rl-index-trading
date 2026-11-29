"""Pre-registered analysis (../PREREGISTRATION.md). Usage: python analyse.py"""
import glob, json
from pathlib import Path
import numpy as np, pandas as pd
CODE = Path('/private/tmp/claude-501/-Users-paulrusing-Library-Mobile-Documents-com-apple-CloudDocs-PR-iCloud-Work-Personal-Programming-Github-Repos-hybrid-rl-index-trading/7a3f9e90-fc0f-4394-a9ee-0d765a98fc6c/scratchpad/wt5')
rows = []
for f in glob.glob(str(CODE / 'data/research_models/2026-11-29_cd_asof_paired/*.json')):
    m = json.load(open(f))
    for fo in m['folds']:
        rows.append(dict(preset=m['preset'], cat=m['preset'][0], arm=m['arm'], seed=m['seed'], **fo))
df = pd.DataFrame(rows)
df = df[df.preset != 'c2']  # DEVIATION: c2 fails pre-registered window check (5d > 1d)
print("runs:", df.groupby(['preset', 'arm']).seed.nunique().unstack().to_dict('index'))
# pre-registered validity check: identical validation windows across arms (c 1 day, d 7 days)
tol = {'c': pd.Timedelta(days=1), 'd': pd.Timedelta(days=7)}
vw = df.groupby(['preset', 'fold', 'arm'])[['val_start', 'val_end']].first()
vw = vw.apply(pd.to_datetime)
bad = []
for (p, fo), g in vw.groupby(level=[0, 1]):
    for col in ('val_start', 'val_end'):
        if (g[col].max() - g[col].min()) > tol[p[0]]: bad.append((p, fo, col))
assert not bad, f"validation windows differ across arms beyond tolerance: {bad[:5]}"
unit = df.groupby(['preset', 'cat', 'fold', 'arm']).dir_auc.mean().unstack('arm')       # seed-averaged
col = df.groupby(['cat', 'arm']).collapsed.mean().unstack('arm')
print("\ncollapse rate by category x arm:\n", col.round(3)); print("mean dir_auc by preset x arm:\n", unit.groupby('preset').mean().round(4))
rng = np.random.default_rng(0)
def boot(d, n=20000):
    d = np.asarray(d); b = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return d.mean(), np.quantile(b, .025), np.quantile(b, .975)
res = {}
for name, d in {'pooled N-O': (unit['N'] - unit['O']).dropna(),
                'c N-O': (unit['N'] - unit['O']).dropna().xs('c', level='cat'),
                'd N-O': (unit['N'] - unit['O']).dropna().xs('d', level='cat'),
                'd NV-O': (unit['NV'] - unit['O']).dropna().xs('d', level='cat') if 'NV' in unit else pd.Series(dtype=float),
                'd N-NV': (unit['N'] - unit['NV']).dropna().xs('d', level='cat') if 'NV' in unit else pd.Series(dtype=float)}.items():
    if len(d) == 0: continue
    m, lo, hi = boot(d); res[name] = (m, lo, hi); print(f"{name:11s} mean {m:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  (n={len(d)} units)")
for p, g in unit.groupby('preset'): print(f"   {p}: N-O {(g['N'] - g['O']).mean():+.4f}")
interp = {c: (col.loc[c, 'N'] <= .25 and col.loc[c, 'O'] <= .25) for c in col.index}
wins = [c for c in ('c', 'd') if interp[c] and res[f'{c} N-O'][1] > 0 and col.loc[c, 'N'] <= col.loc[c, 'O']]
worse = [c for c in ('c', 'd') if res[f'{c} N-O'][2] < 0]
print("\ninterpretable categories (collapse <=25% in both arms):", interp)
print("DECISION (pre-registered rule):", "FLIP RECOMMENDED for review" if wins and not worse else "NO FLIP (production definition stays)",
      "| winning:", wins, "| significantly worse:", worse)
