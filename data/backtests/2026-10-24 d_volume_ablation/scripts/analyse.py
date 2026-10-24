"""Pre-registered analysis (../PREREGISTRATION.md). Usage: python analyse.py"""
import json, glob
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[4]
rows = []
for f in glob.glob(str(ROOT / 'data/research_models/2026-10-24_d_volume_ablation/*.json')):
    m = json.load(open(f))
    for fo in m['folds']:
        rows.append(dict(preset=m['preset'], arm=m['arm'], seed=m['seed'], **fo))
df = pd.DataFrame(rows)
# identical validation windows across arms (pre-registered check)
vw = df.groupby(['preset', 'fold', 'arm'])[['val_start', 'val_end']].first().unstack('arm')
for p in ['val_start', 'val_end']:
    assert (vw[p].nunique(axis=1) == 1).all(), f"val windows differ across arms ({p})"
print("runs per arm:", df.groupby('arm').seed.nunique().to_dict(), "| per (preset,arm) seeds:",
      df.groupby(['preset', 'arm']).seed.nunique().min(), "| val windows identical across arms: yes")
print("n_train fold0 by arm:", df[df.fold == 0].groupby(['preset', 'arm']).n_train.first().unstack().to_dict('index'))
unit = df.groupby(['preset', 'fold', 'arm']).dir_auc.mean().unstack('arm')     # seed-averaged, 24 fold units
print("\nmean dir_auc by preset x arm (seed-averaged):\n", unit.groupby('preset').mean().round(4))
print("collapse rate by arm:", df.groupby('arm').collapsed.mean().round(3).to_dict(),
      "| by preset x arm:", df.groupby(['preset', 'arm']).collapsed.mean().round(2).unstack().to_dict('index'))
rng = np.random.default_rng(0)
def boot(d, n=20000):
    d = d.to_numpy(); idx = rng.integers(0, len(d), (n, len(d))); b = d[idx].mean(1)
    return d.mean(), np.quantile(b, .025), np.quantile(b, .975), (b > 0).mean()
out = {}
for name, (x, y) in {'volume C-B': ('C', 'B'), 'history A-B': ('A', 'B'), 'C-A': ('C', 'A')}.items():
    m, lo, hi, pp = boot(unit[x] - unit[y]); out[name] = (m, lo, hi, pp)
    print(f"{name:12s} mean {m:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  P(>0) {pp:.3f}   (24 fold units)")
    for p in ['d1', 'd2', 'd3']:
        dd = (unit[x] - unit[y]).loc[p]; print(f"    {p}: {dd.mean():+.4f} ({(dd > 0).sum()}/8 folds > 0)")
cr = df.groupby('arm').collapsed.mean()
m, lo, hi, _ = out['volume C-B']
keep = lo > 0 and out['C-A'][0] >= 0
print("\nDECISION (pre-registered rule):", "KEEP volume (arm C)" if keep else "DROP volume; d trains price-only on full history (arm A)",
      "| arms with >25% collapse (not interpreted):", [a for a in cr.index if cr[a] > 0.25])
