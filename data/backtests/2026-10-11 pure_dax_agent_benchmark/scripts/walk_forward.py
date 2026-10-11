"""Walk-forward retrain of one preset on the pure-DAX series at production's resolved config.

Usage: python walk_forward.py <preset> [seed] [n_folds_override]
Writes fold results (pickle) + a resolved-config JSON under data/research_models/2026-10-11_pure_dax_benchmark/.
No checkpoints are written anywhere (walk_forward_validate's fold models are throwaway; model_save_directory=None).
"""
from common import *
import json, pickle, time, sys
import numpy as np, pandas as pd, torch
import src.pipeline.predictors as P
import src.pipeline.evaluation as E

preset = sys.argv[1]
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
nf_override = int(sys.argv[3]) if len(sys.argv) > 3 else None
torch.set_num_threads(int(__import__('os').environ.get('WF_THREADS', '2')))
cat = preset[0]
dm = make_data_manager()

# Production geometry from PredictorManager.preset_type_dict (same table LSTMPredictor uses)
SR, HOUR, BEFORE, RW, FH = P.PredictorManager(data_manager=None).preset_type_dict[preset] if False else {
    'b1': (60, 16, True, 42, 14), 'b2': (60, 16, True, 70, 14), 'c1': (840, 16, True, 15, 3),
    'c2': (840, 16, True, 40, 5), 'd1': (4200, 16, True, 16, 2), 'd2': (4200, 16, True, 24, 3),
    'd3': (4200, 16, True, 48, 6)}[preset]

# Resolve production's ACTUAL config from the live-eligible checkpoint (not assumed)
pm = P.PredictorManager(data_manager=dm, initialisation_dir=SAVED_MODELS, recursive=True, not_older_than_n_days=30)
prod = pm.get_predictors_by_type_sorted(architecture='LSTM', preset_type=preset, return_instances=True, k_best=1)[0]
config = {k: getattr(prod, k) for k in P.STAGE_B_CONFIG_KEYS}
config = {k: (v.item() if hasattr(v, 'item') else v) for k, v in config.items()}
assert (config['rolling_window_size'], config['forecast_horizon']) == (RW, FH)
assert (prod.sampling_rate_minutes, prod.daily_prediction_hour, prod.predict_before_daily_prediction_hour) == (SR, HOUR, BEFORE)
assert P.STAGE_B_CATEGORY_FRAME[cat][0] == SR
extra_prod = {k: getattr(prod, k, None) for k in ['use_pre_lstm_fc_layer', 'use_final_hidden_state', 'batch_size',
              'initial_lr', 'magnitude_weight', 'early_stopping_patience']}

# price series exactly as PredictorManager._resolve_price_series resolves it for production
price = pm._resolve_price_series(cat)
vol = None
if config['use_volume_feature']:
    vol = pm._resolve_volume_series(cat)
    end = min(price.index.max(), vol.index.max()); price = price.loc[:end]; vol = vol.loc[:end]

# In-process extension only (no library edit): category 'b' fold defaults; volume injection per fold.
E._CATEGORY_FOLD_DEFAULTS.setdefault('b', {'n_folds': 16, 'val_window_days': 182, 'n_train_epochs': 200})
_Base = P.LSTMPredictor
class _VolInjectingLSTM(_Base):
    def __init__(self, price_series=None, **kw):
        if kw.get('use_volume_feature'):
            kw['volume_series'] = vol.reindex(price_series.index)
            assert kw['volume_series'].notna().all()
        super().__init__(price_series=price_series, **kw)
P.LSTMPredictor = _VolInjectingLSTM

n_folds = nf_override or (8 if cat == 'd' else 16)
val_days = 365 if cat == 'd' else 182
meta = dict(preset=preset, seed=seed, category=cat, n_folds=n_folds, val_window_days=val_days,
            n_train_epochs=200, early_stopping_patience=10, resolved_config=config,
            production_checkpoint=prod.name, production_checkpoint_file=pm.get_predictor(prod.name)['file_path'].name
            if hasattr(pm.get_predictor(prod.name)['file_path'], 'name') else str(pm.get_predictor(prod.name)['file_path']),
            production_extra=extra_prod,
            price_series=dict(n=len(price), start=str(price.index.min()), end=str(price.index.max()),
                              last_level=float(price.iloc[-1]), min=float(price.min())),
            volume_used=vol is not None)
print(json.dumps(meta, indent=1, default=str), flush=True)
t0 = time.time()
res = E.walk_forward_validate(config, category=cat, price_series=price, n_folds=n_folds, val_window_days=val_days,
                              n_train_epochs=200, early_stopping_patience=10, seed=seed, verbose=True)
meta['runtime_s'] = time.time() - t0
meta['folds'] = [dict(fold=r.fold, train_end=str(r.train_end), val_start=str(r.val_start), val_end=str(r.val_end),
                      n_train=r.n_train, n_val=r.n_val, hit_rate=r.hit_rate_val, dir_auc=r.dir_auc,
                      psr=r.pred_std_ratio, collapsed=r.collapsed, best_epoch=r.best_epoch, epochs=r.n_epochs_ran)
                 for r in res]
tag = f"{preset}_seed{seed}" + (f"_nf{nf_override}" if nf_override else "")
with open(RESEARCH_MODELS / f"wf_{tag}.pkl", 'wb') as f: pickle.dump(res, f)
with open(RESEARCH_MODELS / f"wf_{tag}.json", 'w') as f: json.dump(meta, f, indent=1, default=str)
print('DONE', tag, round(meta['runtime_s']), 's', flush=True)
