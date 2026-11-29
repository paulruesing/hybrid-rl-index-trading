"""One (preset, arm, seed) walk-forward run for the paired old-vs-as-of test. See ../PREREGISTRATION.md.
Usage: python run_arm.py <c1|c2|d1|d2|d3> <O|N|NV> <seed>
Code comes from this checkout; data/saved_models and data/ are READ from HYBRIDRL_ROOT (default: this checkout), outputs are
written only under <this checkout>/data/research_models/2026-11-29_cd_asof_paired/. No checkpoints are written anywhere."""
import json, os, sys, time
from pathlib import Path
CODE = Path(__file__).resolve().parents[4]; sys.path.insert(0, str(CODE))
import warnings; warnings.filterwarnings('ignore')
import pandas as pd
import torch
from src.pipeline.preprocessing import StockPriceDataManager
import src.pipeline.predictors as P
import src.pipeline.evaluation as E

preset, arm, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
cat = preset[0]
assert arm in ('O', 'N', 'NV') and (arm != 'NV' or cat == 'd')
torch.set_num_threads(int(os.environ.get('WF_THREADS', '2')))
DATA = Path(os.environ.get('HYBRIDRL_ROOT', CODE)) / 'data'
OUT = CODE / 'data' / 'research_models' / '2026-11-29_cd_asof_paired'; OUT.mkdir(parents=True, exist_ok=True)
FOLDS = {'c': (8, 182), 'd': (5, 365)}


def manager(definition):
    return StockPriceDataManager(ticker_symbol='DAX', download_dir=DATA / 'minutely_price_downloads',
                                 interpolated_files_dir=DATA / 'interpolated_prices_dax', alpha_vantage_api_key='UNUSED',
                                 env_sampling_rate_minutes=60, price_source='dukascopy_index', is_etf_price_data=False,
                                 manual_operating_h_tuple=(9, 18), intraday_download_dir=DATA / 'intraday_price_downloads_dax',
                                 daily_download_dir=DATA / 'daily_price_downloads_dax', cd_price_definition=definition,
                                 use_sql_price_store=bool(os.environ.get('DATABASE_URL')))


dm_old, dm_new = manager('interpolated_intraday'), manager('asof_daily_close')
pm = P.PredictorManager(data_manager=dm_old, initialisation_dir=DATA / 'saved_models', recursive=True, not_older_than_n_days=30)
prod = pm.get_predictors_by_type_sorted(architecture='LSTM', preset_type=preset, return_instances=True, k_best=1)[0]
config = {k: getattr(prod, k) for k in P.STAGE_B_CONFIG_KEYS}
config = {k: (v.item() if hasattr(v, 'item') else v) for k, v in config.items()}
prod_volume = bool(getattr(prod, 'use_volume_feature', False))

get = lambda dm, kind: (dm.c_interp_prices if cat == 'c' else dm.d_interp_prices) if kind == 'price' else \
    (dm.c_interp_volume if cat == 'c' else dm.d_interp_volume)
p_old, p_new = get(dm_old, 'price').sort_index(), get(dm_new, 'price').sort_index()
v_old = get(dm_old, 'volume').sort_index() if cat == 'd' else None
v_new = get(dm_new, 'volume').sort_index() if cat == 'd' else None

# common end T: c -> latest timestamp in both; d -> each series' last row <= min(ends)
if cat == 'c':
    T = max(p_old.index.intersection(p_new.index)); p_old, p_new = p_old.loc[:T], p_new.loc[:T]
else:
    T = min(p_old.index.max(), p_new.index.max()); p_old, p_new = p_old.loc[:T], p_new.loc[:T]
if arm == 'O':
    price, use_vol, vol = p_old, (cat == 'd' and prod_volume), v_old
elif arm == 'N':
    price, use_vol, vol = p_new, False, None
else:   # NV: as-of with volume, from the volume start
    price = p_new.loc[v_new[v_new > 0].index.min():]; use_vol, vol = True, v_new
config['use_volume_feature'] = bool(use_vol)

if use_vol:
    vol = vol.reindex(price.index)
    assert vol.notna().all(), f"{arm}: volume missing for {int(vol.isna().sum())} price rows"
    _Base = P.LSTMPredictor
    class _VolInjectingLSTM(_Base):
        def __init__(self, price_series=None, **kw):
            if kw.get('use_volume_feature'):
                kw['volume_series'] = vol.reindex(price_series.index); assert kw['volume_series'].notna().all()
            super().__init__(price_series=price_series, **kw)
    P.LSTMPredictor = _VolInjectingLSTM

n_folds, val_days = FOLDS[cat]
t0 = time.time()
res = E.walk_forward_validate(config, category=cat, price_series=price, n_folds=n_folds, val_window_days=val_days,
                              n_train_epochs=200, early_stopping_patience=10, seed=seed, verbose=False)
meta = dict(preset=preset, arm=arm, seed=seed, resolved_config=config, production_checkpoint=prod.name,
            common_end=str(T), price_start=str(price.index.min()), price_end=str(price.index.max()), n_price=len(price),
            runtime_s=time.time() - t0,
            folds=[dict(fold=r.fold, train_end=str(r.train_end), val_start=str(r.val_start), val_end=str(r.val_end),
                        n_train=r.n_train, n_val=r.n_val, hit_rate=r.hit_rate_val, dir_auc=r.dir_auc,
                        psr=r.pred_std_ratio, collapsed=r.collapsed, best_epoch=r.best_epoch,
                        selection=getattr(r, 'selection', None)) for r in res])
tag = f"{preset}_{arm}_seed{seed}"
json.dump(meta, open(OUT / f"{tag}.json", 'w'), indent=1, default=str)
print('DONE', tag, round(meta['runtime_s']), 's', 'mean auc', round(sum(f['dir_auc'] for f in meta['folds']) / len(meta['folds']), 4), flush=True)
