from typing import Literal
import numpy as np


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
                 weighting_scheme: Literal['equal', 'explicit', 'skill'] = 'equal',
                 predictor_weights: [float] = None,
                 predictor_names: [str] = None,
                 predictor_skill_scores: dict = None,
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
        weighting_scheme : {'equal', 'explicit', 'skill'}, default 'equal'
            How `get_decision` averages `potential_estimates` across predictors.
            - 'equal': plain, unweighted mean (byte-identical to the historical `np.mean` behaviour).
            - 'explicit': weighted average using the caller-supplied `predictor_weights` vector.
            - 'skill': weighted average using per-predictor weights resolved from
              `predictor_skill_scores`, ordered according to `predictor_names`.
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
        else:
            raise ValueError(f"Unknown weighting_scheme: {weighting_scheme}")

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
        # weight by tendency:
        avg_tendency = np.mean(tendency_estimates) if tendency_estimates is not None and len(tendency_estimates) != 0 else 0

        # todo: can this be sped up? e.g. threshold sorting -> slicing -> selecting largest element
        # select action based on thresholds:
        for ind, lower in enumerate(self.lower_thresholds):
            # derive upper threshold (or set to inf if last ind)
            upper = self.lower_thresholds[ind + 1] if ind + 1 < len(self.lower_thresholds) else np.inf
            # check for threshold and return respective action if met
            if lower < avg_potential < upper:
                return self.actions[ind]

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