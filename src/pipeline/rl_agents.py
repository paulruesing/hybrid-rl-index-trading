from pathlib import Path
from typing import Literal, Union
import numpy as np
import pandas as pd


##### Shared "patience mechanism" helpers (reused by MultiProductAgent and MovingAverageAgent) #####
def _ema_update(previous: Union[float, None], new_value: float, halflife_days: float) -> float:
    """
    Standard exponential-moving-average update, using this project's own half-life convention
    (`RESEARCH_ROADMAP.md` sec 2.2's loss-design recency weighting: `weight = exp(-lambda * days_ago)`,
    `lambda = ln(2) / half_life`) applied here to a per-call running signal rather than a per-sample
    loss weight: `alpha = 1 - exp(-ln(2) / halflife_days)`, `ema = alpha * new_value + (1 - alpha) * previous`.

    Parameters
    ----------
    previous : float or None
        The EMA's previous value. None means there is no history yet (the very first observation);
        in that case `new_value` is returned unchanged (nothing to smooth against yet).
    new_value : float
        The latest raw observation to fold into the EMA.
    halflife_days : float
        Half-life, in whatever unit the caller's own "one step = one day" convention uses (see each
        caller's own day-index docstring).

    Returns
    -------
    float
        The updated EMA value.
    """
    if previous is None:
        return new_value
    alpha = 1 - np.exp(-np.log(2) / halflife_days)
    return alpha * new_value + (1 - alpha) * previous


def _classify_action_side(action: int, long_actions: set, short_actions: set) -> Union[str, None]:
    """
    Classify an encoded action index into a coarse position 'side' for the min-holding-period
    mechanism. Returns 'long' for any buy_long/sell_long action, 'short' for any buy_short/sell_short
    action, and None for the no-op action (0) or anything unrecognised. Both a not-yet-established
    entry side (None) and a raw action's side of None are always compatible with any lock state --
    only a genuine long<->short flip is ever suppressed (see `_apply_min_holding_period`).
    """
    if action == 0:
        return None
    if action in long_actions:
        return 'long'
    if action in short_actions:
        return 'short'
    return None


def _apply_min_holding_period(raw_action: int, current_day, state: dict, min_holding_days: int,
                              long_actions: set, short_actions: set) -> int:
    """
    Shared min-holding-period safety net, reused (not duplicated) by `MultiProductAgent.get_decision`
    and `MovingAverageAgent.predict`.

    Once a non-flat action is taken, suppresses any action whose 'side' (long vs. short -- see
    `_classify_action_side`) differs from the entry action's side for `min_holding_days` (in whatever
    unit `current_day`/`state['entry_day']` are expressed in -- a plain int call-counter for
    `MultiProductAgent`, which has no access to real calendar timestamps in `predict()`/
    `get_decision()`; a real `pd.Timestamp` for `MovingAverageAgent`, which does). Adjusting leverage
    magnitude within the same side, unwinding (sell_long/sell_short) actions on the same side, and the
    flat/no-op action (0) are always permitted -- only a direct long<->short flip is suppressed, and
    suppression replaces the flipped decision with 0 (no trade this step) rather than picking a
    substitute leveraged action.

    Parameters
    ----------
    raw_action : int
        The action the underlying decision logic (`get_decision`) would return absent this mechanism.
    current_day : int or pd.Timestamp
        The caller's own notion of "what day is it" -- must support subtraction against
        `state['entry_day']` (a plain int difference, or a `pd.Timedelta` with a `.days` attribute).
    state : dict
        Mutable, caller-owned state with keys `'entry_day'` and `'entry_side'` (both `None` until the
        first non-flat action is taken). Mutated in place.
    min_holding_days : int
        `0` disables this mechanism entirely (returns `raw_action` unchanged -- byte-identical to the
        pre-existing behaviour).
    long_actions : set of int
        Action indices belonging to the 'long' side (`buy_long_actions | sell_long_actions`).
    short_actions : set of int
        Action indices belonging to the 'short' side (`buy_short_actions | sell_short_actions`).

    Returns
    -------
    int
        `raw_action`, or `0` if `raw_action` was suppressed as a same-lock-window reversal.
    """
    if not min_holding_days:
        return raw_action

    raw_side = _classify_action_side(raw_action, long_actions, short_actions)

    entry_day = state.get('entry_day')
    locked = False
    if entry_day is not None:
        elapsed = current_day - entry_day
        elapsed_days = elapsed.days if hasattr(elapsed, 'days') else elapsed
        locked = elapsed_days < min_holding_days

    if locked:
        if raw_side is not None and raw_side != state['entry_side']:
            return 0  # suppress reversal: force a no-op instead of flipping direction mid-lock
        return raw_action  # same-side adjustment/unwind, or flat: always permitted

    # No active lock (either never entered, or the previous lock has expired): this decision is free
    # to (re)establish a new entry if it is itself non-flat.
    if raw_side is not None:
        state['entry_day'] = current_day
        state['entry_side'] = raw_side
    return raw_action


##### Shared volatility-regime helpers (reused by MultiProductAgent and MovingAverageAgent) #####
# RESEARCH_ROADMAP.md sec 4.2's 2026-07-22 addendum: momentum is regime-dependent (momentum crashes
# cluster in specific volatility regimes, per Daniel/Moskowitz), so a trailing-volatility-conditioned
# MAXIMUM leverage-tier cap is a defensible, tractable first version of a regime filter on top of the
# existing decision layer -- not continuous/proportional position sizing (an RLTradingEnv trade-sizing
# change, explicitly out of scope here), but a discrete cap on which leverage tier the agent's raw
# action is allowed to select, reusing the SAME action-index arithmetic MultiProductAgent.__init__
# already uses to build self.actions (agenda-style task's own instruction: re-derive the tier-to-action
# mapping from the actual code, don't assume a specific numbering).

def compute_trailing_volatility_series(daily_price_series: pd.Series, window_days: int = 20,
                                       annualize: bool = True) -> pd.Series:
    """
    Build a trailing realised-volatility series suitable for `vol_regime_series` (the shared
    vol-regime leverage cap on `MultiProductAgent`/`MovingAverageAgent`, see module docstring above).

    Rolling standard deviation of log returns over `window_days` TRADING days (not calendar days) --
    the caller must pass an already daily-sampled price series (one observation per trading day, e.g.
    `MovingAverageAgent`'s own private `_daily_price_series`, or an equivalent series built via
    `rl_environments.compute_daily_step_timestamps`), not a raw intraday series -- otherwise the window
    would silently span a different real-world timeframe than `window_days` implies.

    Parameters
    ----------
    daily_price_series : pd.Series
        Datetime-indexed, one-observation-per-trading-day price series.
    window_days : int, default 20
        Trailing window length, in trading days, for the realised-volatility estimate. Default of 20
        (~1 trading month) mirrors the standard realised-volatility convention in the time-series
        momentum literature this mechanism is motivated by (Moskowitz/Ooi/Pedersen scale position size
        by a trailing ~1-month realised-vol estimate) -- long enough to smooth single-day noise, short
        enough to react to a genuine regime shift within weeks rather than a whole quarter.
    annualize : bool, default True
        Multiply the raw daily-return std by `sqrt(252)` so the series reads in conventional
        "annualised volatility" units (e.g. 0.20 = 20%/year), matching the units this module's
        `vol_leverage_caps` thresholds are documented to assume.

    Returns
    -------
    pd.Series
        Datetime-indexed trailing volatility series. `NaN` for the first `window_days` entries, where
        no full trailing window exists yet -- the cap-resolution helper below treats a `NaN`/missing
        reading as "no cap" (fail open), the same convention every other patience mechanism in this
        module uses for its own None/unset default.
    """
    log_returns = np.log(daily_price_series / daily_price_series.shift(1))
    vol = log_returns.rolling(window_days).std()
    if annualize:
        vol = vol * np.sqrt(252)
    return vol


def _align_step_cursor(step_timestamp_list: list, start_timestamp: pd.Timestamp) -> int:
    """
    Shared alignment primitive, reused (not duplicated) by `MultiProductAgent.align_to` and
    `MovingAverageAgent.align_to`. Locates `start_timestamp` in `step_timestamp_list` and returns its
    index -- this is what actually guarantees lock-step with the paired environment, not a shared
    starting INDEX (see each class's own `align_to` docstring).

    Raises
    ------
    ValueError
        If `start_timestamp` is not found -- signals a misconfiguration (e.g. mismatched price_series
        or daily_prediction_hour between the agent and the paired environment), not silently tolerated.
    """
    return step_timestamp_list.index(start_timestamp)


def _advance_step_cursor(step_timestamp_list: list, step_ind: int) -> int:
    """
    Shared cursor-advance primitive, reused (not duplicated) by `MultiProductAgent` and
    `MovingAverageAgent`. Advances `step_ind` by exactly 1, then skips any subsequent `None` entries
    (spots with no price data for that day/hour combination) -- copied verbatim in spirit from
    `RLTradingEnv.current_step_timestamp`'s own stepping rule (`rl_environments.py`), so an agent
    stepping via this helper stays in lock-step with the paired environment for the whole backtest.
    """
    step_ind += 1
    while step_ind < len(step_timestamp_list) and step_timestamp_list[step_ind] is None:
        step_ind += 1
    return step_ind


def _resolve_vol_regime_max_tiers(vol_regime_series: Union[pd.Series, None], timestamp: pd.Timestamp,
                                  vol_leverage_caps) -> Union[int, None]:
    """
    Resolve the maximum PERMITTED LEVERAGE-TIER COUNT (not a specific tier index -- see
    `_apply_vol_regime_cap`) for the current volatility regime, via an as-of (not exact-date) lookup
    against `vol_regime_series` -- the same lookup discipline
    `predictors.ReplayPredictor.predict`'s as-of fix established (an exact-date match silently drops
    the signal on any day `vol_regime_series` itself wasn't computed at, e.g. a gap or a different
    sampling cadence -- `.asof()` instead replays the most recently known trailing-vol reading).

    Parameters
    ----------
    vol_regime_series : pd.Series or None
        Precomputed, time-indexed trailing-volatility series (e.g.
        `compute_trailing_volatility_series`'s output). `None` disables the mechanism entirely.
    timestamp : pd.Timestamp
        The current step's timestamp to look up.
    vol_leverage_caps : tuple of (float, int) or None
        Ascending-by-threshold sequence of `(vol_threshold, max_permitted_tiers)` pairs.
        `max_permitted_tiers` is a COUNT (not an index): the leverage-tier ordinals `0 .. count-1`
        (`0` = the lowest, `n_leverage_categories - 1` = the highest, exactly `MultiProductAgent`'s own
        internal tier ordering) remain selectable once trailing vol reaches/exceeds `vol_threshold`;
        `0` forces flat. `None`/empty disables the mechanism entirely (byte-identical to unset).

    Returns
    -------
    int or None
        `None` if no cap should be applied this step (mechanism disabled, or no trailing-vol reading
        available yet -- e.g. still inside the trailing window's own warm-up: "fail open", matching
        every other patience mechanism's None/unset convention in this module). Otherwise the resolved
        `max_permitted_tiers` count.
    """
    if vol_regime_series is None or not vol_leverage_caps:
        return None
    trailing_vol = vol_regime_series.asof(timestamp)
    if trailing_vol is None or (isinstance(trailing_vol, float) and np.isnan(trailing_vol)):
        return None  # no reading yet (e.g. inside the trailing window's own warm-up) -- fail open

    max_tiers = None  # uncapped until the first threshold is cleared
    for threshold, permitted_tiers in vol_leverage_caps:  # ascending-threshold order, caller's responsibility
        if trailing_vol >= threshold:
            max_tiers = permitted_tiers
    return max_tiers


def _apply_vol_regime_cap(action: int, max_tiers: Union[int, None]) -> int:
    """
    Downgrade `action`'s leverage tier to the highest tier `max_tiers` still permits (or force flat,
    action `0`, if `max_tiers == 0`), reusing the SAME action-index arithmetic
    `MultiProductAgent.__init__` uses to build `self.actions` in the first place --
    `action = (subtype + 1) + 4 * tier`, where `tier` is the 0-indexed leverage-tier ordinal (ascending
    with leverage) and `subtype in {0: buy_long, 1: sell_long, 2: buy_short, 3: sell_short}` -- rather
    than re-deriving the mapping via a lookup into `self.actions`/`self.lower_thresholds`.

    Only applied to BUY actions (subtype 0/2: buy_long/buy_short -- opening or increasing exposure).
    SELL actions (subtype 1/3, unwind) and the flat action (`0`) are always passed through unchanged --
    mirroring `_apply_min_holding_period`'s own "unwinding/flat is always permitted" carve-out: a cap on
    MAXIMUM exposure has no defensible reason to block reducing exposure.

    Parameters
    ----------
    action : int
        The action index to (possibly) downgrade -- the output of the existing threshold-lookup and
        patience-mechanism (EMA smoothing, min-holding-period) post-processing.
    max_tiers : int or None
        `_resolve_vol_regime_max_tiers`'s output. `None` disables the mechanism for this call
        (returns `action` unchanged -- byte-identical to today's behaviour).

    Returns
    -------
    int
        `action` unchanged, `action` downgraded to the highest permitted tier's equivalent buy action,
        or `0` (flat) if `max_tiers == 0`.
    """
    if max_tiers is None or action == 0:
        return action
    tier, subtype = divmod(action - 1, 4)
    if subtype not in (0, 2):  # sell_long/sell_short (unwind) -- always permitted, unaffected
        return action
    if max_tiers <= 0:
        return 0  # regime forces flat
    if tier < max_tiers:  # already within the permitted range
        return action
    capped_tier = max_tiers - 1  # highest tier still permitted
    return subtype + 4 * capped_tier + 1


class MultiProductAgent:
    """
    Manual trading agent callable with RLTradingEnv observations.

    This is a base class for agents that make decisions based on multi-input observation types. The default
    decision logic uses potential estimates to determine an action via preset thresholds. Users may override
    the `get_decision` method to implement custom decision strategies.
    """

    def __init__(self,
                 observation_types: [Literal['potential', 'tendency', 'cash', 'holding']],
                 observation_horizons_minute: [int],
                 n_leverage_categories: int,
                 include_open_leverage_category: bool = False,
                 abs_potential_threshold_steps: (float, float, float) = (.0025, .0075, .015),
                 potential_treshold_horizon_days: int = 90,
                 weighting_scheme: Literal['equal', 'explicit', 'skill', 'inverse_variance'] = 'equal',
                 predictor_weights: [float] = None,
                 predictor_names: [str] = None,
                 predictor_skill_scores: dict = None,
                 predictor_error_variances: dict = None,
                 signal_smoothing_halflife_days: float = None,
                 min_holding_days: int = 0,
                 vol_regime_series: pd.Series = None,
                 vol_leverage_caps: tuple = None,
                 price_series: pd.Series = None,
                 daily_prediction_hour: int = None,
                 ):
        """
        Initialize a MultiProductAgent instance.

        Parameters
        ----------
        observation_types : list of {'potential', 'tendency', 'cash', 'holding'}
            The types of observations the agent expects in a fixed order, e.g.
            ['potential', 'cash', 'holding'].
        observation_horizons_minute : list of int
            The forecast horizon in minutes of each observation of type 'potential' or 'tendency'.
            Enter None for other.
        n_leverage_categories : int
            Number of leverage categories to consider when determining actions.
        include_open_leverage_category : bool, default False
            Whether to include an open-ended leverage category for very high/low potentials.
        abs_potential_threshold_steps : tuple of float, default (.0025, .0075, .015)
            Thresholds unit is expected return on investment over next potential_treshold_horizon_days days.
            Threshold steps that define zones of potential:
            - Below the first threshold: no action.
            - Between first and second: opposite direction products are sold.
            - Between second and third: products are bought in the estimated direction.
            Thresholds are linearly scaled according to the number of leverage categories.
            Thresholds unit is expected return on investment over next 30 days.
        potential_treshold_horizon_days : int, default is 90
            Days corresponding to defined potential tresholds. Environment observations will be scaled to such.
        weighting_scheme : {'equal', 'explicit', 'skill', 'inverse_variance'}, default 'equal'
            How `get_decision` averages `potential_estimates` across predictors.
            - 'equal': plain, unweighted mean (byte-identical to the historical `np.mean` behaviour).
            - 'explicit': weighted average using the caller-supplied `predictor_weights` vector.
            - 'skill': weighted average using per-predictor weights resolved from
              `predictor_skill_scores`, ordered according to `predictor_names`.
            - 'inverse_variance': weighted average with weights `1/predictor_error_variances[name]`
              (2026-07-27) -- the diagonal (no cross-predictor covariance) case of classical
              forecast-combination theory (Bates-Granger): a noisier predictor counts less. Distinct
              from 'skill' (which uses a positive-is-better score like ValHR directly as the weight,
              not its inverse-error-variance); this is the first weighting scheme in this class with an
              actual statistical minimum-variance-combination justification. The full covariance-matrix
              version (accounting for correlated errors across predictors, not just each one's own
              variance) is NOT implemented here -- it requires cross-predictor residuals aligned on a
              shared time index, which categories b/c/d don't share (different native cadences); left
              as a documented follow-up, not a silent simplification.
        predictor_weights : list of float, optional
            Required iff `weighting_scheme == 'explicit'`. Averaging weights, in the same order as
            the 'potential'-typed entries of `observation_types`.
        predictor_names : list of str, optional
            Required iff `weighting_scheme == 'skill'`. Names of the predictors backing the
            'potential'-typed entries of `observation_types`, in the same order -- used to look up
            each predictor's weight in `predictor_skill_scores`. Must be unique (agenda §1.2: a
            duplicate name would silently misalign weights against `potential_estimates`).
        predictor_skill_scores : dict, optional
            Required iff `weighting_scheme == 'skill'`. `{predictor_name: positive float}` mapping,
            caller-resolved from whichever source it trusts (e.g. `PredictorManager`'s
            `validation_hit_rate`, or a manually-verified Stage C Dir AUC mapping). Not resolved
            inside this class -- `rl_agents.py` stays decoupled from `predictors.py`.
        predictor_error_variances : dict, optional
            Required iff `weighting_scheme == 'inverse_variance'`. `{predictor_name: positive float}`
            mapping of each predictor's own forecast-error variance (e.g. `var(predictions_val[:,-1] -
            targets_val[:,-1])` from its own held-out validation split or walk-forward folds) --
            caller-resolved, same decoupling rationale as `predictor_skill_scores`.
        signal_smoothing_halflife_days : float, optional
            `None`/`0` (default) preserves today's exact behaviour unchanged. When set, `get_decision`
            maintains a private trailing EMA of the already-resolved `avg_potential` scalar (i.e. the
            weighted average computed by `weighting_scheme`, not each raw predictor input separately)
            across sequential calls, using `alpha = 1 - exp(-ln(2)/halflife_days)`. The smoothed
            value -- not the raw `avg_potential` -- is what gets compared against
            `self.lower_thresholds`. The first call has no history to smooth against, so it uses the
            raw value unchanged. This is a "patience mechanism": a well-smoothed signal crosses
            thresholds less often, reducing decision whipsaw without a separate rebalance-frequency
            cap.
        min_holding_days : int, default 0
            `0` (default) disables this mechanism entirely (today's exact behaviour). When set to a
            positive integer, once the agent takes a non-flat action, any action that would *reverse*
            direction (long -> short or short -> long) is suppressed (forced to the flat/no-op action
            0) for `min_holding_days` calls from when that position was entered. Adjusting leverage
            magnitude within the same direction, unwinding (selling) the same side, or going flat are
            always permitted. Tracked via a private call-counter "day index" (this class has no access
            to real calendar timestamps in `predict()`/`get_decision()` -- only the observation
            vector -- so one `predict()`/`get_decision()` call is treated as one "day"; this is an
            approximation, since a single `RLTradingEnv.step()` can occasionally skip more than one
            real calendar day when price data is missing for a slot).
        vol_regime_series : pd.Series, optional
            `None` (default) preserves today's exact behaviour unchanged (byte-identical -- no
            alignment machinery is even built, see `price_series`/`daily_prediction_hour` below). When
            set, a precomputed, time-indexed trailing-volatility series (e.g.
            `compute_trailing_volatility_series`'s output) this agent looks up (as-of, not exact-date --
            same lookup discipline as `predictors.ReplayPredictor.predict`'s as-of fix) at each step's
            timestamp to resolve a maximum-leverage-tier cap (`vol_leverage_caps`) applied as the FINAL
            post-processing step in `get_decision`, after the existing threshold-lookup and both other
            patience mechanisms (EMA smoothing, min-holding-period). This is the "patience/risk"
            mechanism from `RESEARCH_ROADMAP.md` sec 4.2's 2026-07-22 addendum: cap exposure in
            high-volatility regimes, uncapped otherwise.
        vol_leverage_caps : tuple of (float, int), optional
            Required (non-`None`/non-empty) for `vol_regime_series` to have any effect. Ascending-by-
            threshold sequence of `(vol_threshold, max_permitted_tiers)` pairs, e.g.
            `((0.20, 3), (0.35, 1))` -- once trailing (annualised) vol reaches/exceeds `0.20`, only the
            lowest 3 leverage tiers remain selectable for BUY actions; once it reaches `0.35`, only the
            lowest 1 (i.e. forced to `leverage_categories`' smallest bracket); a `max_permitted_tiers`
            of `0` forces flat. `max_permitted_tiers` is a COUNT of tiers (0-indexed ordinals
            `0 .. count-1`), not a real leverage multiplier -- this class never receives the actual
            `leverage_categories` values (only their count), so tiers are addressed the same way
            `n_leverage_categories` already addresses them everywhere else in this class. Below the
            lowest threshold, or while no trailing-vol reading is available yet, no cap applies (fail
            open). Only ever downgrades BUY actions (opening/increasing exposure); SELL (unwind) and
            flat actions are always passed through unchanged (mirrors `min_holding_days`' own carve-out
            -- a cap on maximum exposure has no defensible reason to block reducing exposure).
        price_series : pd.Series, optional
            Required iff `vol_regime_series` is set (ignored otherwise). The SAME price series the
            paired `RLTradingEnv` uses -- this agent has no other source of "what day is it" (unlike
            `MovingAverageAgent`, it never reads price values from this series, only builds its own
            `_step_timestamp_list` from it via `rl_environments.compute_daily_step_timestamps`, so its
            per-trading-day timestamp sequence is, by construction, identical to the paired
            environment's own). The driver must call `align_to(env.current_step_timestamp)` right after
            `env.reset()`, exactly mirroring `MovingAverageAgent`'s own driver contract.
        daily_prediction_hour : int, optional
            Required iff `vol_regime_series` is set (ignored otherwise). Must match the paired
            environment's own (anchor) predictor's `daily_prediction_hour` for the two per-day
            timestamp sequences to agree (same constraint `MovingAverageAgent` documents).
        """
        self.observation_types = observation_types
        self.observation_horizons_minute = observation_horizons_minute

        # sanity check:
        if len(observation_horizons_minute) != len(self.observation_types):
            raise ValueError(
                "observation_types array needs to match length of observation_horizons_minute. Provide None entry in the latter for 'cash' or 'holding' observations.")
        for type, horizon in zip(observation_types, observation_horizons_minute):
            if type == 'potential' or type == 'tendency':
                if horizon is None: raise ValueError(
                    "None observation_horizon_minute entry is only allowed for 'cash' or 'holding' types.")

        self.potential_treshold_horizon_days = potential_treshold_horizon_days

        # initialise thresholds
        self.abs_potential_threshold_steps = abs_potential_threshold_steps
        if not include_open_leverage_category: n_leverage_categories -= 1  # remove (last_leverage, inf) category
        buy_long_thresholds = np.linspace(abs_potential_threshold_steps[1], abs_potential_threshold_steps[2],
                                          n_leverage_categories)  # within this range longs are bought
        sell_long_thresholds = (np.linspace(abs_potential_threshold_steps[0], abs_potential_threshold_steps[1],
                                            n_leverage_categories, endpoint=False) * -1)[
                               ::-1]  # within this range longs are sold, reversed because first highest leverages are sold
        buy_short_thresholds = (buy_long_thresholds * -1)[::-1]  # and vice versa
        sell_short_thresholds = (sell_long_thresholds * -1)[::-1]

        # intialise actions:
        buy_long_actions = list(range(1, 4 * n_leverage_categories + 1, 4))
        sell_long_actions = list(range(2, 4 * n_leverage_categories + 1, 4))
        buy_short_actions = list(range(3, 4 * n_leverage_categories + 1, 4))[::-1]
        sell_short_actions = list(range(4, 4 * n_leverage_categories + 1, 4))[::-1]

        # join:
        self.lower_thresholds = np.concat(
            [[-np.inf], buy_short_thresholds, sell_long_thresholds, sell_short_thresholds, buy_long_thresholds])
        self.actions = np.concat([buy_short_actions, sell_long_actions, [0], sell_short_actions, buy_long_actions])

        # 'side' sets for the min-holding-period mechanism (below): a long-side action either opens or
        # unwinds a long position; a short-side action either opens or unwinds a short position. Action
        # 0 (no-op) belongs to neither set (see _classify_action_side).
        self._long_actions = set(buy_long_actions) | set(sell_long_actions)
        self._short_actions = set(buy_short_actions) | set(sell_short_actions)

        # initialise patience mechanisms (both no-ops at their defaults -- byte-identical to the
        # historical behaviour unless explicitly enabled):
        self.signal_smoothing_halflife_days = signal_smoothing_halflife_days
        self.min_holding_days = min_holding_days
        self._ema_state = None  # None until the first get_decision() call establishes it
        self._holding_state = {'entry_day': None, 'entry_side': None}
        self._day_index = 0  # incremented once per get_decision() call; see min_holding_days docstring

        # initialise vol-regime leverage cap (also a no-op at its default -- byte-identical to the
        # historical behaviour unless explicitly enabled). Unlike the other two patience mechanisms,
        # this one needs real calendar-timestamp access (an as-of lookup against vol_regime_series, not
        # a call-counter approximation) -- so it needs its own private step-timestamp cursor, built and
        # driven exactly like MovingAverageAgent's own (see align_to() below).
        self.vol_regime_series = vol_regime_series
        self.vol_leverage_caps = vol_leverage_caps
        self._step_timestamp_list = None
        self._step_ind = None  # unset until align_to() is called by the comparison driver
        if vol_regime_series is not None:
            if price_series is None or daily_prediction_hour is None:
                raise ValueError("vol_regime_series requires both price_series and daily_prediction_hour "
                                 "(this class has no other source of calendar timestamps -- see the "
                                 "vol_regime_series docstring).")
            # deferred import to avoid a circular import at module-load time (rl_environments.py imports
            # MultiProductAgent from this module at its own top level) -- mirrors MovingAverageAgent's
            # own identical deferred import, see its constructor for the full reasoning.
            from src.pipeline.rl_environments import compute_daily_step_timestamps
            self._step_timestamp_list = compute_daily_step_timestamps(price_series, {daily_prediction_hour})

        # initialise predictor weighting scheme:
        self.weighting_scheme = weighting_scheme
        if weighting_scheme == 'equal':
            self._predictor_weights = None  # np.average(x, weights=None) == np.mean(x): byte-identical
        elif weighting_scheme == 'explicit':
            if predictor_weights is None:
                raise ValueError("weighting_scheme='explicit' requires predictor_weights.")
            self._predictor_weights = np.asarray(predictor_weights, dtype=float)
        elif weighting_scheme == 'skill':
            if predictor_names is None or predictor_skill_scores is None:
                raise ValueError("weighting_scheme='skill' requires both predictor_names and predictor_skill_scores.")
            if len(set(predictor_names)) != len(predictor_names):
                raise ValueError("predictor_names must be unique -- a duplicate name would silently misalign "
                                 "weights against potential_estimates (agenda §1.2).")
            missing = [n for n in predictor_names if n not in predictor_skill_scores]
            if missing:
                raise ValueError(f"predictor_skill_scores missing entries for: {missing}")
            raw = np.array([predictor_skill_scores[n] for n in predictor_names], dtype=float)
            if not np.all(np.isfinite(raw)) or np.any(raw <= 0):
                raise ValueError("predictor_skill_scores must be finite and strictly positive (they are averaging weights).")
            self._predictor_weights = raw
        elif weighting_scheme == 'inverse_variance':
            if predictor_names is None or predictor_error_variances is None:
                raise ValueError("weighting_scheme='inverse_variance' requires both predictor_names and "
                                 "predictor_error_variances.")
            if len(set(predictor_names)) != len(predictor_names):
                raise ValueError("predictor_names must be unique -- a duplicate name would silently misalign "
                                 "weights against potential_estimates (agenda §1.2).")
            missing = [n for n in predictor_names if n not in predictor_error_variances]
            if missing:
                raise ValueError(f"predictor_error_variances missing entries for: {missing}")
            variances = np.array([predictor_error_variances[n] for n in predictor_names], dtype=float)
            if not np.all(np.isfinite(variances)) or np.any(variances <= 0):
                raise ValueError("predictor_error_variances must be finite and strictly positive.")
            self._predictor_weights = 1.0 / variances  # np.average normalises internally -- no need to
                                                        # divide by the sum ourselves
        else:
            raise ValueError(f"Unknown weighting_scheme: {weighting_scheme}")

    def align_to(self, start_timestamp: pd.Timestamp) -> None:
        """
        Align this agent's internal step cursor to the paired environment's current timestamp.

        Only meaningful (and only needs calling) when `vol_regime_series` was provided at construction
        time -- mirrors `MovingAverageAgent.align_to` exactly (both call the shared
        `_align_step_cursor` helper), so a vol-regime-aware `MultiProductAgent` is driven with the
        identical `env.reset()` -> `agent.align_to(env.current_step_timestamp)` handshake already
        established for `MovingAverageAgent`.

        Parameters
        ----------
        start_timestamp : pd.Timestamp
            The environment's current step timestamp (`env.current_step_timestamp`) to align to.

        Raises
        ------
        RuntimeError
            If `vol_regime_series`/`price_series` were not provided at construction time -- there is no
            step-timestamp cursor to align (this agent doesn't need alignment unless vol-regime
            awareness is enabled).
        ValueError
            If `start_timestamp` is not found in this agent's own timestamp sequence -- signals a
            misconfiguration (e.g. mismatched price_series or daily_prediction_hour between this agent
            and the paired environment), not silently tolerated.
        """
        if self._step_timestamp_list is None:
            raise RuntimeError("align_to() called but vol_regime_series/price_series were not provided "
                              "at construction time -- there is no step-timestamp cursor to align "
                              "(alignment is only needed when vol-regime awareness is enabled).")
        self._step_ind = _align_step_cursor(self._step_timestamp_list, start_timestamp)

    def describe(self) -> str:
        """
        Describe the threshold ranges and associated actions.

        Returns
        -------
        str
            Human-readable explanation of threshold-action mappings.
        """
        intro_str = "------------------- KOCertificate Instance -------------------\n\n"
        lines = [f"{self.potential_treshold_horizon_days}-Day-Return-Threshold -> Action Mapping:"]
        for threshold_ind, lower in enumerate(self.lower_thresholds):
            upper = self.lower_thresholds[threshold_ind + 1] if threshold_ind + 1 < len(self.lower_thresholds) else np.inf
            action = self.actions[threshold_ind]
            lines.append(f"  {lower:>8.5f} < potential < {upper:>8.5f}  -->  action {action}")
        threshold_explanation_str = "\n".join(lines)
        return intro_str + threshold_explanation_str

    #### str operators ####
    def __repr__(self) -> str:
        """
        Official string representation of the agent.

        Returns
        -------
        str
            Developer-friendly string summarizing configuration and thresholds.
        """
        return self.describe()

    def __str__(self) -> str:
        """
        Informal string representation of the agent.

        Returns
        -------
        str
            Readable summary for end-users.
        """
        return self.describe()

    def __call__(self, observation: np.ndarray):
        """
        Make the agent callable.

        Parameters
        ----------
        observation : np.ndarray
            Observation vector matching the order and type specified in `observation_types`.

        Returns
        -------
        tuple of (int, float)
            The selected action and a placeholder (NaN) for compatibility with DQN agents.
        """
        return self.predict(observation)

    def get_decision(self, potential_estimates: [float], tendency_estimates: [int] = None, cash: float = None,
                     holding: float = None) -> int:
        """
        Make a decision based on provided observations.

        Parameters
        ----------
        potential_estimates : list of float
            Estimates of market potential per asset. Positive indicates long signal, negative short. Unit is expected_return / self.potential_treshold_horizon_days.
        tendency_estimates : list of int, optional
            Optional binary indicators of recent direction; 1 for upward, 0 for downward.
        cash : float, optional
            Available cash for trading.
        holding : float, optional
            Current position holding.

        Returns
        -------
        int
            Encoded action index indicating the type and direction of trade.
        """
        # average estimates, weighted according to self.weighting_scheme (see __init__):
        if self._predictor_weights is not None and len(potential_estimates) != len(self._predictor_weights):
            raise ValueError(
                f"potential_estimates has {len(potential_estimates)} entries but predictor_weights/"
                f"predictor_names resolved to {len(self._predictor_weights)} -- ensemble composition changed "
                f"without updating the weight vector (agenda §1.2/§2.3).")
        avg_potential = np.average(potential_estimates, weights=self._predictor_weights)

        # optional patience mechanism 1: EMA-smooth the RESOLVED signal (post-averaging), not each raw
        # predictor input separately. None/0 (default) is byte-identical to the historical behaviour.
        if self.signal_smoothing_halflife_days:
            self._ema_state = _ema_update(self._ema_state, avg_potential, self.signal_smoothing_halflife_days)
            effective_potential = self._ema_state
        else:
            effective_potential = avg_potential

        # weight by tendency:
        avg_tendency = np.mean(tendency_estimates) if tendency_estimates is not None and len(tendency_estimates) != 0 else 0

        # todo: can this be sped up? e.g. threshold sorting -> slicing -> selecting largest element
        # select action based on thresholds:
        raw_action = None
        for ind, lower in enumerate(self.lower_thresholds):
            # derive upper threshold (or set to inf if last ind)
            upper = self.lower_thresholds[ind + 1] if ind + 1 < len(self.lower_thresholds) else np.inf
            # check for threshold and select respective action if met
            if lower < effective_potential < upper:
                raw_action = self.actions[ind]
                break

        # optional patience mechanism 2: suppress a direction reversal within min_holding_days of the
        # last entry. 0 (default) is byte-identical to the historical behaviour.
        action = _apply_min_holding_period(raw_action, self._day_index, self._holding_state,
                                           self.min_holding_days, self._long_actions, self._short_actions)
        self._day_index += 1

        # optional patience mechanism 3: cap the raw action's leverage tier according to the current
        # trailing-volatility regime (RESEARCH_ROADMAP.md sec 4.2's 2026-07-22 addendum). Applied as the
        # FINAL post-processing step, after both other patience mechanisms. None/unset (default) is
        # byte-identical to the historical behaviour -- self.vol_regime_series is None whenever this
        # wasn't explicitly enabled at construction time, and _resolve_vol_regime_max_tiers/
        # _apply_vol_regime_cap are both no-ops in that case.
        if self.vol_regime_series is not None:
            if self._step_ind is None:
                raise RuntimeError(
                    "MultiProductAgent.get_decision() called with vol_regime_series set, but align_to() "
                    "has not been called yet -- the driver constructing a vol-regime-aware "
                    "MultiProductAgent must call align_to(env.current_step_timestamp) right after "
                    "env.reset(), mirroring MovingAverageAgent's own driver contract "
                    "(ma_agent_parametrisation_loop).")
            today = self._step_timestamp_list[self._step_ind]
            max_tiers = _resolve_vol_regime_max_tiers(self.vol_regime_series, today, self.vol_leverage_caps)
            action = _apply_vol_regime_cap(action, max_tiers)
            self._step_ind = _advance_step_cursor(self._step_timestamp_list, self._step_ind)

        return action

    def predict(self, observation: np.ndarray) -> (int, None):
        """
        Compute the action to take based on the current observation.

        Parameters
        ----------
        observation : np.ndarray
            A vector of features corresponding to the expected `observation_types`.

        Returns
        -------
        tuple of (int, float)
            Action index and NaN placeholder for compatibility with typical RL agents.
        """
        # sanity check
        if len(self.observation_types) != len(observation): raise ValueError(
            "observation_types have to be specified (precisely) for each entry in observation array.")

        # treat observations by type:
        potential_estimates = np.array([], dtype=np.float64)
        tendency_estimates = np.array([], dtype=np.float64)  # 1 should be up, 0 down
        cash = holding = np.nan
        for type, horizon_minutes, obs in zip(self.observation_types, self.observation_horizons_minute, observation):
            if type == 'potential':
                obs = obs / horizon_minutes * self.potential_treshold_horizon_days * 24 * 60  # scale per minute and then to per self.potential_treshold_horizon_days days
                potential_estimates = np.append(potential_estimates, [obs])
            elif type == 'tendency':
                tendency_estimates = np.append(tendency_estimates, [obs])
            elif type == 'cash':
                cash = obs
            elif type == 'holding':
                holding = obs

        return self.get_decision(potential_estimates=potential_estimates, tendency_estimates=tendency_estimates,
                                 cash=cash,
                                 holding=holding), np.nan  # return NaN at second pos because commonly DQN agents return also next state


class MovingAverageAgent:
    """
    Technical moving-average-crossover baseline agent, directly comparable to `MultiProductAgent`.

    Built by **composition**, not subclassing: it holds a private `MultiProductAgent` instance purely
    to reuse its production threshold-to-action table (`lower_thresholds`/`actions`/`get_decision`) --
    guaranteeing bit-for-bit the same action-space encoding as the ML-based agent it is meant to be
    benchmarked against, rather than a parallel reimplementation that could drift. It never calls the
    inner agent's `predict()` (that method's horizon-rescaling is real-predictor-specific and doesn't
    apply to an already-scaled moving-average signal) -- only `get_decision` directly.

    Unlike `MultiProductAgent`, this agent needs its own, independent access to price history and to
    "what day it is" (the observation vector `RLTradingEnv` hands to `predict()` carries neither). It
    derives its own per-trading-day timestamp sequence via `rl_environments.compute_daily_step_timestamps`
    -- the exact same helper `RLTradingEnv` uses internally -- so its sequence is, by construction,
    identical to the paired environment's own `step_timestamp_list` whenever both are built from the
    same (price_series, daily_prediction_hour) inputs. Lock-step with the environment is then
    established via an explicit `align_to()` handshake (called by the comparison driver immediately
    after `env.reset()`, using `env.current_step_timestamp` as the anchor) rather than by assuming a
    shared starting index -- a private, independently-incrementing step counter would silently desync
    from the environment the first time `step_timestamp_list` skips a gap (a `None` entry; see
    `rl_environments.py`'s `current_step_timestamp` property and `RLTradingEnv.step`).
    """

    def __init__(self,
                 price_series: pd.Series = None,
                 price_csv_path: Union[str, Path] = None,
                 price_column: str = 'close',
                 date_column: str = 'date',
                 daily_prediction_hour: int = 16,
                 short_window_days: int = 20,
                 long_window_days: int = 60,
                 n_moving_averages: Literal[2, 3] = 2,
                 mid_window_days: int = None,
                 signal_scale: float = 1.0,
                 n_leverage_categories: int = 5,
                 include_open_leverage_category: bool = False,
                 abs_potential_threshold_steps: (float, float, float) = (.0025, .0075, .015),
                 potential_treshold_horizon_days: int = 90,
                 signal_smoothing_halflife_days: float = None,
                 min_holding_days: int = 0,
                 vol_regime_series: pd.Series = None,
                 vol_leverage_caps: tuple = None,
                 ):
        """
        Initialize a MovingAverageAgent instance.

        Parameters
        ----------
        price_series : pd.Series, optional
            Datetime-indexed price series this agent computes its own crossover signal from. Either
            this or `price_csv_path` must be provided. Should be the SAME price series (or an
            identical one) as the paired environment's, for a fair comparison (agenda §4.3).
        price_csv_path : Union[str, Path], optional
            Path to a CSV file containing price data, used if `price_series` is not provided directly.
        price_column : str, default 'close'
            Column name to read as price, if loading from `price_csv_path`.
        date_column : str, default 'date'
            Column name to read as the datetime index, if loading from `price_csv_path`.
        daily_prediction_hour : int, default 16
            Hour of day this agent "predicts" at -- must match the paired environment's anchor
            predictor's own `daily_prediction_hour` for the two per-day timestamp sequences to agree.
        short_window_days : int, default 20
            Length (in trading days) of the short moving-average window.
        long_window_days : int, default 60
            Length (in trading days) of the long moving-average window (and hence of the trailing
            price window this agent slices per prediction).
        n_moving_averages : {2, 3}, default 2
            Whether to use a plain short/long crossover (2) or an additional mid_window_days leg (3).
        mid_window_days : int, optional
            Required iff `n_moving_averages == 3`. Length (in trading days) of the mid window.
        signal_scale : float, default 1.0
            Multiplier calibrating the raw crossover gap into
            `potential_treshold_horizon_days`-return units, matching what `get_decision` expects.
        n_leverage_categories : int, default 5
            Passed straight through to the private, action-space-only `MultiProductAgent` instance.
        include_open_leverage_category : bool, default False
            Passed straight through to the private, action-space-only `MultiProductAgent` instance.
        abs_potential_threshold_steps : tuple of float, default (.0025, .0075, .015)
            Passed straight through to the private, action-space-only `MultiProductAgent` instance.
        potential_treshold_horizon_days : int, default 90
            Passed straight through to the private, action-space-only `MultiProductAgent` instance.
        signal_smoothing_halflife_days : float, optional
            `None`/`0` (default) preserves today's exact behaviour unchanged. When set, this agent
            maintains its own private trailing EMA of its raw crossover signal (`_compute_signal`'s
            output) across sequential `predict()` calls -- using the same
            `alpha = 1 - exp(-ln(2)/halflife_days)` convention as `MultiProductAgent`'s own
            `signal_smoothing_halflife_days` -- and passes the *smoothed* signal, not the raw one, to
            the delegated `get_decision` call. Deliberately NOT forwarded to the private
            `_threshold_agent` (which is left at its own `signal_smoothing_halflife_days=None`
            default) to avoid smoothing the same signal twice.
        min_holding_days : int, default 0
            `0` (default) disables this mechanism entirely (today's exact behaviour). When set,
            reuses the same min-holding-period logic as `MultiProductAgent` (a direction reversal is
            suppressed for `min_holding_days` *calendar* days from the last entry) -- but, unlike
            `MultiProductAgent`, this agent tracks real calendar days via its own
            `_step_timestamp_list`/`align_to()` machinery (§3.3), not a call-counter proxy, since it
            already has genuine calendar awareness. Also deliberately NOT forwarded to the private
            `_threshold_agent`, for the same reason as above.
        vol_regime_series : pd.Series, optional
            `None` (default) preserves today's exact behaviour unchanged. When set, reuses the same
            vol-regime leverage-cap mechanism as `MultiProductAgent` (`RESEARCH_ROADMAP.md` sec 4.2's
            2026-07-22 addendum) -- applied after both other patience mechanisms, using this agent's own
            already-available `today`/`_step_ind` (no separate alignment machinery needed, unlike
            `MultiProductAgent`, since this agent already has genuine calendar awareness -- see class
            docstring). Also deliberately NOT forwarded to the private `_threshold_agent`, for the same
            reason as the other two patience mechanisms above.
        vol_leverage_caps : tuple of (float, int), optional
            Required (non-`None`/non-empty) for `vol_regime_series` to have any effect. See
            `MultiProductAgent`'s own docstring for the exact `(vol_threshold, max_permitted_tiers)`
            semantics -- identical here.

        Raises
        ------
        ValueError
            If neither `price_series` nor `price_csv_path` is provided, if `n_moving_averages == 3`
            without `mid_window_days`, or if the window lengths aren't strictly increasing.
        """
        if price_series is None and price_csv_path is None:
            raise ValueError("Either price_series or price_csv_path must be provided.")

        if price_series is None:
            price_file = pd.read_csv(price_csv_path).dropna(axis=0)
            price_file[date_column] = pd.to_datetime(price_file[date_column])
            price_series = price_file.set_index(date_column)[price_column].astype(float)

        # clean and sort (mirrors KOCertificate's own de-duplication approach, financial_products.py):
        price_series = price_series[~price_series.index.duplicated(keep='first')].sort_index()
        self.price_series = price_series

        if n_moving_averages not in (2, 3):
            raise ValueError("n_moving_averages must be 2 or 3.")
        if n_moving_averages == 3 and mid_window_days is None:
            raise ValueError("mid_window_days is required when n_moving_averages == 3.")
        if n_moving_averages == 3 and not (short_window_days < mid_window_days < long_window_days):
            raise ValueError("Windows must satisfy short_window_days < mid_window_days < long_window_days.")
        if n_moving_averages == 2 and not (short_window_days < long_window_days):
            raise ValueError("Windows must satisfy short_window_days < long_window_days.")

        self.daily_prediction_hour = daily_prediction_hour
        self.short_window_days = short_window_days
        self.long_window_days = long_window_days
        self.n_moving_averages = n_moving_averages
        self.mid_window_days = mid_window_days
        self.signal_scale = signal_scale

        # patience mechanisms (both no-ops at their defaults; own private state, deliberately not
        # shared with self._threshold_agent -- see constructor docstring):
        self.signal_smoothing_halflife_days = signal_smoothing_halflife_days
        self.min_holding_days = min_holding_days
        self._ema_state = None
        self._holding_state = {'entry_day': None, 'entry_side': None}
        self.vol_regime_series = vol_regime_series
        self.vol_leverage_caps = vol_leverage_caps

        # private, action-space-only agent: constructed purely to reuse its lower_thresholds/actions/
        # get_decision (the exact production threshold-to-action table) -- its own predict() is never
        # called (observation_types/observation_horizons_minute below are dummies, only read by
        # MultiProductAgent.__init__'s own validation, never exercised through predict()).
        self._threshold_agent = MultiProductAgent(
            observation_types=['potential'], observation_horizons_minute=[1],
            n_leverage_categories=n_leverage_categories,
            include_open_leverage_category=include_open_leverage_category,
            abs_potential_threshold_steps=abs_potential_threshold_steps,
            potential_treshold_horizon_days=potential_treshold_horizon_days,
        )

        # deferred import to avoid a circular import at module-load time (rl_environments.py imports
        # MultiProductAgent from this module at its own top level; importing rl_environments back at
        # THIS module's top level would deadlock the import graph either way round). By construction-
        # time (i.e. here, inside __init__, not at module scope), both modules are always either fully
        # loaded already or in the process of being loaded by a caller that will finish loading this
        # module first -- either way this local import resolves cleanly.
        from src.pipeline.rl_environments import compute_daily_step_timestamps
        self._step_timestamp_list = compute_daily_step_timestamps(self.price_series, {daily_prediction_hour})

        # one price observation per trading day (at daily_prediction_hour), keyed by timestamp --
        # this IS the "trailing N-day window" this agent's *_window_days parameters refer to. Reusing
        # the same per-day timestamp sequence used for alignment guarantees the two never disagree
        # about what a "day" is.
        valid_timestamps = [ts for ts in self._step_timestamp_list if ts is not None]
        self._daily_price_series = self.price_series.loc[valid_timestamps]

        self._step_ind = None  # unset until align_to() is called by the comparison driver

    def align_to(self, start_timestamp: pd.Timestamp) -> None:
        """
        Align this agent's internal step cursor to the paired environment's current timestamp.

        Locates `start_timestamp` in `self._step_timestamp_list` and sets the internal cursor there.
        This is what actually guarantees lock-step with the environment -- not a shared starting
        INDEX (the two agents' own "window ready" starting points can differ arbitrarily; only the
        calendar timestamp at each step must match). Called by the comparison driver immediately after
        `env.reset()`, using `env.current_step_timestamp` as the anchor.

        Parameters
        ----------
        start_timestamp : pd.Timestamp
            The environment's current step timestamp (`env.current_step_timestamp`) to align to.

        Raises
        ------
        ValueError
            If `start_timestamp` is not found in this agent's own timestamp sequence -- signals a
            misconfiguration (e.g. mismatched price_series or daily_prediction_hour between this
            agent and the paired environment), not silently tolerated.
        """
        self._step_ind = _align_step_cursor(self._step_timestamp_list, start_timestamp)

    def _compute_signal(self, today: pd.Timestamp) -> float:
        """
        Compute the moving-average crossover signal for the trailing window ending at `today`.

        Parameters
        ----------
        today : pd.Timestamp
            The trading day (present in `self._daily_price_series`) to compute the signal for.

        Returns
        -------
        float
            Crossover signal in `potential_treshold_horizon_days`-return units (matching what
            `get_decision` expects).
        """
        pos = self._daily_price_series.index.get_loc(today)
        window = self._daily_price_series.iloc[pos - self.long_window_days + 1: pos + 1]
        if len(window) < self.long_window_days:
            raise ValueError(
                f"Not enough trailing daily history ({len(window)} available) for "
                f"long_window_days={self.long_window_days} at {today}.")

        short_ma = window.iloc[-self.short_window_days:].mean()
        long_ma = window.mean()  # window itself is long_window_days long

        if self.n_moving_averages == 2:
            signal = self.signal_scale * (short_ma - long_ma) / long_ma
        else:  # n_moving_averages == 3: average the (short, mid) and (mid, long) gap signals.
            # documented extension point (agenda §3.4) -- not the primary benchmark arm.
            mid_ma = window.iloc[-self.mid_window_days:].mean()
            signal = self.signal_scale * .5 * (((short_ma - mid_ma) / mid_ma) + ((mid_ma - long_ma) / long_ma))

        return float(signal)

    def predict(self, observation: np.ndarray) -> (int, float):
        """
        Compute the action to take based on the current observation.

        Extracts cash/holding from the last two entries of `observation` (mirroring
        `MultiProductAgent.predict`'s own parsing -- `current_observation`'s shape is
        `[...potentials..., cash, holding]` regardless of which agent consumes it), computes this
        agent's own crossover-derived signal from its private price window, and delegates to
        `get_decision` directly (bypassing `MultiProductAgent.predict`'s horizon-rescaling, which is
        real-predictor-specific and does not apply to this already-scaled signal).

        Parameters
        ----------
        observation : np.ndarray
            A vector of features as handed out by `RLTradingEnv.current_observation` (potentials,
            cash, holding). This agent reads only the last two entries; the potentials are ignored.

        Returns
        -------
        tuple of (int, float)
            Action index and NaN placeholder, matching `MultiProductAgent.predict`'s return
            convention (for interchangeability with `RLTradingEnv.run_env_backtest`).

        Raises
        ------
        RuntimeError
            If `align_to()` has not been called yet (no defined "today" to compute a signal for).
        """
        if self._step_ind is None:
            raise RuntimeError("MovingAverageAgent.predict() called before align_to() -- the comparison "
                              "driver must call align_to(env.current_step_timestamp) right after "
                              "env.reset(), before the first predict() call (agenda §3.3).")

        cash = observation[-2]
        holding = observation[-1]

        today = self._step_timestamp_list[self._step_ind]
        raw_signal = self._compute_signal(today)

        # optional patience mechanism 1: EMA-smooth the raw crossover signal itself, before delegation
        # (None/0, the default, is byte-identical to the historical behaviour):
        if self.signal_smoothing_halflife_days:
            self._ema_state = _ema_update(self._ema_state, raw_signal, self.signal_smoothing_halflife_days)
            effective_signal = self._ema_state
        else:
            effective_signal = raw_signal

        action = self._threshold_agent.get_decision(potential_estimates=[effective_signal], tendency_estimates=None,
                                                    cash=cash, holding=holding)

        # optional patience mechanism 2: suppress a direction reversal within min_holding_days of the
        # last entry, tracked via this agent's own real calendar day ('today'), not a call-counter
        # proxy (0, the default, is byte-identical to the historical behaviour):
        action = _apply_min_holding_period(action, today, self._holding_state, self.min_holding_days,
                                           self._threshold_agent._long_actions, self._threshold_agent._short_actions)

        # optional patience mechanism 3: vol-regime leverage cap (RESEARCH_ROADMAP.md sec 4.2's
        # 2026-07-22 addendum) -- same shared cap-resolution/application helpers as MultiProductAgent,
        # using this agent's own already-available 'today' (no separate alignment machinery needed,
        # unlike MultiProductAgent -- see class/constructor docstrings). None/unset (default) is
        # byte-identical to the historical behaviour.
        if self.vol_regime_series is not None:
            max_tiers = _resolve_vol_regime_max_tiers(self.vol_regime_series, today, self.vol_leverage_caps)
            action = _apply_vol_regime_cap(action, max_tiers)

        # advance own cursor exactly like RLTradingEnv.current_step_timestamp does (rl_environments.py):
        # a plain +=1, then skip any None entries (spots with no data for that day/hour combination).
        self._step_ind = _advance_step_cursor(self._step_timestamp_list, self._step_ind)

        return action, np.nan

    def __call__(self, observation: np.ndarray):
        """
        Make the agent callable, mirroring `MultiProductAgent.__call__`.

        Parameters
        ----------
        observation : np.ndarray
            Observation vector as handed out by `RLTradingEnv.current_observation`.

        Returns
        -------
        tuple of (int, float)
            The selected action and a placeholder (NaN) for compatibility with DQN agents.
        """
        return self.predict(observation)

    @property
    def lower_thresholds(self) -> np.ndarray:
        """ np.ndarray : Delegates to the private threshold agent's lower_thresholds (agenda §3.2). """
        return self._threshold_agent.lower_thresholds

    @property
    def actions(self) -> np.ndarray:
        """ np.ndarray : Delegates to the private threshold agent's actions (agenda §3.2). """
        return self._threshold_agent.actions

    def describe(self) -> str:
        """
        Describe this agent's moving-average configuration and delegated threshold-action mapping.

        Returns
        -------
        str
            Human-readable summary.
        """
        windows = f"short={self.short_window_days}d, long={self.long_window_days}d"
        if self.n_moving_averages == 3:
            windows += f", mid={self.mid_window_days}d"
        intro_str = (f"------------------- MovingAverageAgent Instance -------------------\n\n"
                    f"Crossover windows ({windows}), signal_scale={self.signal_scale}\n\n")
        return intro_str + self._threshold_agent.describe()

    def __repr__(self) -> str:
        return self.describe()

    def __str__(self) -> str:
        return self.describe()