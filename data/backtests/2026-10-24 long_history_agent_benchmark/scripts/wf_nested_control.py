"""NESTED-CONTROL variant of walk_forward_lh.py (leak diagnostic, 2026-10-24; not part of the pre-registered benchmark).

Identical to walk_forward_lh.py except that each fold's checkpoint selection (best-val-loss restore, early stopping,
plateau LR schedule) runs on an INNER slice at the end of the fold's own training data -- same length as the
fold's validation window, separated from the inner training part by forecast_horizon samples so no target
overlaps -- instead of on the validation window that is then scored. The scored window is never seen in training.
Usage: python wf_nested_control.py <preset> <seed> [--d-volume yes|no]
c/d: as-of daily-close series (#65), folds tiling from before 1996-01 (the first scored month) to the end.
b: as #63 (hourly archive, 16 x 182d folds). No checkpoints are written anywhere.
"""
import sys, os, json, pickle, time, math
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]; sys.path.insert(0, str(ROOT))
import warnings; warnings.filterwarnings('ignore')
import pandas as pd, torch
from src.pipeline.preprocessing import StockPriceDataManager
import src.pipeline.predictors as P
import src.pipeline.evaluation as E

preset, seed = sys.argv[1], int(sys.argv[2])
d_volume = (sys.argv[sys.argv.index('--d-volume') + 1] == 'yes') if '--d-volume' in sys.argv else None
cat = preset[0]
if cat == 'd': assert d_volume is not None, "d needs --d-volume per #67's pre-registered rule"
torch.set_num_threads(int(os.environ.get('WF_THREADS', '2')))
DATA = ROOT / 'data'; OUT = DATA / 'research_models' / '2026-10-24_long_history_benchmark' / 'nested_control'; OUT.mkdir(parents=True, exist_ok=True)
FIRST_SCORED = pd.Timestamp('1996-01-01')

dm = StockPriceDataManager(ticker_symbol='DAX', download_dir=DATA / 'minutely_price_downloads',
                           interpolated_files_dir=DATA / 'interpolated_prices_dax', alpha_vantage_api_key='UNUSED',
                           env_sampling_rate_minutes=60, price_source='dukascopy_index', is_etf_price_data=False,
                           manual_operating_h_tuple=(9, 18), intraday_download_dir=DATA / 'intraday_price_downloads_dax',
                           daily_download_dir=DATA / 'daily_price_downloads_dax', cd_price_definition='asof_daily_close',
                           use_sql_price_store=True)
pm = P.PredictorManager(data_manager=dm, initialisation_dir=DATA / 'saved_models', recursive=True, not_older_than_n_days=30)
prod = pm.get_predictors_by_type_sorted(architecture='LSTM', preset_type=preset, return_instances=True, k_best=1)[0]
config = {k: getattr(prod, k) for k in P.STAGE_B_CONFIG_KEYS}
config = {k: (v.item() if hasattr(v, 'item') else v) for k, v in config.items()}
if cat == 'd': config['use_volume_feature'] = d_volume

price = pm._resolve_price_series(cat)   # c/d: as-of daily close; b: hourly archive
vol = None
if config.get('use_volume_feature'):
    vol = pm._resolve_volume_series(cat)
    price = price.loc[vol.index.min():]; end = min(price.index.max(), vol.index.max())
    price, vol = price.loc[:end], vol.loc[:end].reindex(price.loc[:end].index); assert vol.notna().all()
    _Base = P.LSTMPredictor   # (the nested-selection class when run as the control)
    class _VolInjectingLSTM(_Base):
        def __init__(self, price_series=None, **kw):
            if kw.get('use_volume_feature'):
                kw['volume_series'] = vol.reindex(price_series.index); assert kw['volume_series'].notna().all()
            super().__init__(price_series=price_series, **kw)
    P.LSTMPredictor = _VolInjectingLSTM

from torch.utils.data import DataLoader, Subset
_Outer = P.LSTMPredictor
class _NestedSelectionLSTM(_Outer):
    """Checkpoint selection on an inner tail of the training split; the scored val split stays untouched."""
    _inner = False
    def run_training(self, *a, **k):
        n_tr, n_in, gap = len(self.X_train), len(self.X_val), int(self.forecast_horizon)
        assert n_tr - n_in - gap > n_in, f"fold too small for a nested split ({n_tr} train, {n_in} val)"
        self._inner_fit = list(range(0, n_tr - n_in - gap)); self._inner_sel = list(range(n_tr - n_in, n_tr))
        self._inner = True; NESTED_CHECK.append((n_tr, n_in, len(self._inner_fit)))
        try: return super().run_training(*a, **k)
        finally: self._inner = False; self._predictions_val = self._predictions_train = None
    @property
    def dataloader_train(self):
        if self._inner: return DataLoader(Subset(self.dataset_train, self._inner_fit), batch_size=self.batch_size, shuffle=True)
        return super().dataloader_train
    @property
    def dataloader_val(self):
        if self._inner: return DataLoader(Subset(self.dataset_train, self._inner_sel), batch_size=self.batch_size, shuffle=False)
        return super().dataloader_val
P.LSTMPredictor = _NestedSelectionLSTM
NESTED_CHECK = []

E._CATEGORY_FOLD_DEFAULTS.setdefault('b', {'n_folds': 16, 'val_window_days': 182, 'n_train_epochs': 200})
val_days = {'b': 182, 'c': 182, 'd': 365}[cat]
if cat == 'b':
    n_folds = 16
else:   # tile from one window before FIRST_SCORED to the end
    n_folds = math.ceil((price.index.max() - FIRST_SCORED).days / val_days) + 1
meta = dict(preset=preset, seed=seed, category=cat, n_folds=n_folds, val_window_days=val_days, resolved_config=config,
            production_checkpoint=prod.name, volume_used=vol is not None,
            price_series=dict(n=len(price), start=str(price.index.min()), end=str(price.index.max())))
print(json.dumps(meta, indent=1, default=str), flush=True)
t0 = time.time()
res = E.walk_forward_validate(config, category=cat, price_series=price, n_folds=n_folds, val_window_days=val_days,
                              n_train_epochs=200, early_stopping_patience=10, seed=seed, verbose=False)
meta['runtime_s'] = time.time() - t0
assert len(NESTED_CHECK) >= n_folds, f'nested selection ran {len(NESTED_CHECK)}x for {n_folds} folds -- patch not applied'
meta['nested_selection'] = [dict(n_train=a, n_inner_sel=b, n_inner_fit=c) for a, b, c in NESTED_CHECK]
meta['folds'] = [dict(fold=r.fold, train_end=str(r.train_end), val_start=str(r.val_start), val_end=str(r.val_end),
                      n_train=r.n_train, n_val=r.n_val, hit_rate=r.hit_rate_val, dir_auc=r.dir_auc, psr=r.pred_std_ratio,
                      collapsed=r.collapsed, best_epoch=r.best_epoch) for r in res]
tag = f"{preset}_seed{seed}"
pickle.dump(res, open(OUT / f"wf_{tag}.pkl", 'wb')); json.dump(meta, open(OUT / f"wf_{tag}.json", 'w'), indent=1, default=str)
print('DONE', tag, round(meta['runtime_s']), 's; first val_start', meta['folds'][0]['val_start'], 'n_train fold0', meta['folds'][0]['n_train'], flush=True)
