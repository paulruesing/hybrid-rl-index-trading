"""One (preset, arm, seed) walk-forward run for the d volume ablation. See ../PREREGISTRATION.md.
Usage: python run_arm.py <d1|d2|d3> <A|B|C> <seed>. No checkpoints are written anywhere."""
import sys, json, pickle, time, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]; sys.path.insert(0, str(ROOT))
import warnings; warnings.filterwarnings('ignore')
import torch
from src.pipeline.preprocessing import StockPriceDataManager
import src.pipeline.predictors as P
import src.pipeline.evaluation as E

preset, arm, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
torch.set_num_threads(int(os.environ.get('WF_THREADS', '2')))
DATA = ROOT / 'data'; OUT = DATA / 'research_models' / '2026-10-24_d_volume_ablation'; OUT.mkdir(parents=True, exist_ok=True)
dm = StockPriceDataManager(ticker_symbol='DAX', download_dir=DATA / 'minutely_price_downloads',
                           interpolated_files_dir=DATA / 'interpolated_prices_dax', alpha_vantage_api_key='UNUSED',
                           env_sampling_rate_minutes=60, price_source='dukascopy_index', is_etf_price_data=False,
                           manual_operating_h_tuple=(9, 18), intraday_download_dir=DATA / 'intraday_price_downloads_dax',
                           daily_download_dir=DATA / 'daily_price_downloads_dax', cd_price_definition='asof_daily_close')
pm = P.PredictorManager(data_manager=dm, initialisation_dir=DATA / 'saved_models', recursive=True, not_older_than_n_days=30)
prod = pm.get_predictors_by_type_sorted(architecture='LSTM', preset_type=preset, return_instances=True, k_best=1)[0]
config = {k: getattr(prod, k) for k in P.STAGE_B_CONFIG_KEYS}
config = {k: (v.item() if hasattr(v, 'item') else v) for k, v in config.items()}
config['use_volume_feature'] = (arm == 'C')

price, vol = dm.d_interp_prices, dm.d_interp_volume
if arm in ('B', 'C'):
    price = price.loc[vol.index.min():]
if arm == 'C':
    vol = vol.reindex(price.index); assert vol.notna().all()
    _Base = P.LSTMPredictor
    class _VolInjectingLSTM(_Base):
        def __init__(self, price_series=None, **kw):
            if kw.get('use_volume_feature'):
                kw['volume_series'] = vol.reindex(price_series.index); assert kw['volume_series'].notna().all()
            super().__init__(price_series=price_series, **kw)
    P.LSTMPredictor = _VolInjectingLSTM

t0 = time.time()
res = E.walk_forward_validate(config, category='d', price_series=price, n_folds=8, val_window_days=365,
                              n_train_epochs=200, early_stopping_patience=10, seed=seed, verbose=False)
meta = dict(preset=preset, arm=arm, seed=seed, resolved_config=config, production_checkpoint=prod.name,
            price_start=str(price.index.min()), price_end=str(price.index.max()), n_price=len(price),
            runtime_s=time.time() - t0,
            folds=[dict(fold=r.fold, train_end=str(r.train_end), val_start=str(r.val_start), val_end=str(r.val_end),
                        n_train=r.n_train, n_val=r.n_val, hit_rate=r.hit_rate_val, dir_auc=r.dir_auc,
                        psr=r.pred_std_ratio, collapsed=r.collapsed, best_epoch=r.best_epoch) for r in res])
tag = f"{preset}_{arm}_seed{seed}"
json.dump(meta, open(OUT / f"{tag}.json", 'w'), indent=1, default=str)
print('DONE', tag, round(meta['runtime_s']), 's', 'mean auc', round(sum(f['dir_auc'] for f in meta['folds']) / 8, 4), flush=True)
