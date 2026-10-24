"""Early-stopping label-leak diagnostic for walk_forward_validate's stitched OOS predictions (2026-10-24).

walk_forward_validate early-stops (and restores the best weights) on each fold's validation window, and that
same window is what gets stitched and scored. If that selection leaks the window's labels, a fold's MEAN
prediction tracks that fold's OWN realised mean target, which a model trained on pre-fold data cannot know,
while it does not track the previous fold's mean target, which it could know.

Usage: python leak_diagnostic.py [wf_dir]   (default: the long-history benchmark's walk-forwards)
"""
import sys, pickle, glob, re
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[4]; sys.path.insert(0, str(ROOT))   # FoldResult unpickling needs src
WF = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'data' / 'research_models' / '2026-10-24_long_history_benchmark'
rows = []
for f in sorted(glob.glob(str(WF / 'wf_*_seed*.pkl'))):
    preset, seed = re.search(r'wf_(\w+?)_seed(\d+)\.pkl', f).groups()
    res = pickle.load(open(f, 'rb'))
    P = [r.predictions_val[:, -1] - 1 for r in res]; T = [r.targets_val[:, -1] - 1 for r in res]
    fmP = np.array([p.mean() for p in P]); fmT = np.array([t.mean() for t in T])
    p_all, t_all = np.concatenate(P), np.concatenate(T)
    pw = np.concatenate([p - p.mean() for p in P]); tw = np.concatenate([t - t.mean() for t in T])
    rows.append(dict(preset=preset, seed=int(seed), n_folds=len(res), pooled_ic=np.corrcoef(p_all, t_all)[0, 1],
                     within_fold_ic=np.corrcoef(pw, tw)[0, 1], foldmean_vs_own_target=np.corrcoef(fmP, fmT)[0, 1],
                     foldmean_vs_prev_target=np.corrcoef(fmP[1:], fmT[:-1])[0, 1],
                     collapsed=int(sum(r.collapsed for r in res))))
df = pd.DataFrame(rows).set_index(['preset', 'seed'])
pd.set_option('display.width', 200)
print(df.round(3).to_string())
