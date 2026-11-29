"""
Seed-ensemble predictor wrapper (2026-08-09) -- deploys `FINDINGS_LEDGER.md` #28.

What this is, and its honest limits
-----------------------------------
Seed-ensembling averages several models that differ ONLY in random initialisation (and the batch
shuffling / dropout draws that follow from it). That is a genuine question to raise: it is not
architectural or data diversity. For a non-convex network it still helps, because different
initialisations converge to different local optima and therefore make partly decorrelated errors
(the "deep ensembles" result, Lakshminarayanan et al. 2017). But the honest framing is:

    seed-ensembling reduces VARIANCE, not BIAS.

It cannot fix a systematic blind spot that every seed shares. It is worth doing here specifically
because variance is this project's *measured* problem, not a hypothetical one:

  * #26 -- the agent-level gate pass is 2-of-3 training seeds, not 3-of-3.
  * Widespread fold collapse (c1/c2 at 9/16 collapsed walk-forward folds).
  * #50 -- every decision-layer effect measured so far (subset selection, forward selection,
    analytic weighting) landed INSIDE a ~0.088 Sharpe noise floor. Lowering that floor is a
    precondition for measuring anything else, which makes variance reduction the highest-value
    lever available rather than one more untestable knob.
  * #28 measured the mechanism directly: 3-seed ensembling took d3's fold-mean Dir AUC from 0.593
    (single seed) to 0.662, beating the naive average-of-per-seed-AUCs (0.636) -- that gap is the
    signature of real error decorrelation rather than of merely averaging noise away.

Interface
---------
`RLTradingEnv` touches exactly these predictor attributes (verified by grepping
`rl_environments.py`, not assumed): `name`, `predict`, `rolling_window_size`, `forecast_horizon`,
`sampling_rate_minutes`, `daily_prediction_hour`, `predict_before_daily_prediction_hour`, `verbose`,
and `use_volume_feature` (via `getattr(..., False)`). Those are delegated to the first member, which
is legitimate because every member of a seed ensemble shares the identical geometry and data frame by
construction -- only the weights differ. `predict()` is the one method that actually ensembles.
"""
from typing import Sequence

import numpy as np


class SeedEnsemblePredictor:
    """
    Averages the predictions of several seed replicates of ONE preset.

    Parameters
    ----------
    members : sequence
        Trained predictor instances, all of the same preset/geometry, differing only in seed.
    name : str, optional
        Name to expose. Defaults to the first member's name with a `+Nseed` suffix, so it stays
        recognisable in logs, backtest CSVs and the prediction log.

    Raises
    ------
    ValueError
        If `members` is empty, or if the members disagree on geometry -- averaging predictors with
        different rolling windows/horizons would silently produce a meaningless blend, so it is
        rejected loudly rather than tolerated.
    """

    _GEOMETRY_ATTRS = ('rolling_window_size', 'forecast_horizon', 'sampling_rate_minutes',
                       'daily_prediction_hour', 'predict_before_daily_prediction_hour')

    def __init__(self, members: Sequence, name: str = None):
        members = list(members)
        if not members:
            raise ValueError("SeedEnsemblePredictor needs at least one member.")
        for attr in self._GEOMETRY_ATTRS:
            values = {getattr(m, attr, None) for m in members}
            if len(values) > 1:
                raise ValueError(f"members disagree on {attr!r}: {values} -- a seed ensemble must be "
                                 f"replicates of ONE preset, differing only in random seed.")
        vol = {bool(getattr(m, 'use_volume_feature', False)) for m in members}
        if len(vol) > 1:
            raise ValueError(f"members disagree on use_volume_feature: {vol}.")

        self._members = members
        self.last_dropped = []
        self._name = name or f"{members[0].name}+{len(members)}seed"

    # --- delegated geometry (identical across members by construction) ---
    @property
    def name(self): return self._name
    @property
    def rolling_window_size(self): return self._members[0].rolling_window_size
    @property
    def forecast_horizon(self): return self._members[0].forecast_horizon
    @property
    def sampling_rate_minutes(self): return self._members[0].sampling_rate_minutes
    @property
    def daily_prediction_hour(self): return self._members[0].daily_prediction_hour
    @property
    def predict_before_daily_prediction_hour(self): return self._members[0].predict_before_daily_prediction_hour
    @property
    def use_volume_feature(self): return getattr(self._members[0], 'use_volume_feature', False)
    @property
    def preset_type(self): return getattr(self._members[0], 'preset_type', None)
    @property
    def members(self): return list(self._members)

    @property
    def verbose(self): return getattr(self._members[0], 'verbose', False)
    @verbose.setter
    def verbose(self, value):
        for m in self._members:
            m.verbose = value

    def predict(self, *args, **kwargs):
        """
        Average the member predictions.

        Averages the predicted PRICE PATHS (not, say, the derived potentials) because that is the
        quantity the env consumes downstream, and averaging as late as possible preserves the
        per-member disagreement that supplies the ensemble's benefit. Each member returns
        `(prices, dates)`; the dates are identical across members (same geometry, same input window),
        so the first member's are passed through unchanged.
        """
        outputs, dropped = [], []
        for m in self._members:
            try:
                prices, dates = m.predict(*args, **kwargs)
                if not np.all(np.isfinite(np.asarray(prices, dtype=float))):
                    raise ValueError("non-finite prediction")
                outputs.append((prices, dates))
            except Exception as e:      # one bad member must not take the ensemble down while another is usable
                dropped.append((getattr(m, 'name', repr(m)), repr(e)))
        self.last_dropped = dropped
        if dropped:
            print(f"[WARNING] {self._name}: dropped {len(dropped)}/{len(self._members)} member(s): {dropped}", flush=True)
        if not outputs:
            raise RuntimeError(f"{self._name}: every member failed: {dropped}")
        prices = np.mean(np.stack([np.asarray(p) for p, _ in outputs], axis=0), axis=0)
        return prices, outputs[0][1]

    def __repr__(self):
        return f"<SeedEnsemblePredictor {self._name!r} n_members={len(self._members)}>"
