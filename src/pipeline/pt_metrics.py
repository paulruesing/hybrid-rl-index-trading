import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader


class HitRateMetric(nn.Module):
    def __init__(self):
        """ Hit Rate Metric. Checks how often predictions point into the correct direction of targets. """
        super().__init__()

    def forward(self, predictions, targets, features):
        """ Callable. Requires predictions, targets AND features to work. """
        # convert to tensors (shape is [batch_size, sequence_length]):
        if not isinstance(predictions, torch.Tensor): predictions = torch.Tensor(predictions)
        if not isinstance(targets, torch.Tensor): targets = torch.Tensor(targets)
        if not isinstance(features, torch.Tensor): features = torch.Tensor(features)

        # compare direction of prediction and targets:
        hit_rate_mask = (torch.sign(predictions[:, -1]
                                    - features[:, -1]) == torch.sign(targets[:, -1]
                                                                    - features[:,-1]))  # true if last prediction and last target point in same direction starting from last feature
        return hit_rate_mask.sum() / hit_rate_mask.numel()  # hit rate as ratio


class WeightedMSELoss(nn.Module):
    def __init__(self, step_weights=None, target_scale: float = 100.0):
        """
        Weighted MSE Loss. If step_weights is None, weights all predictions equally.

        Parameters
        ----------
        step_weights : array-like, optional
            Per-forecast-step weights. If None, weights all predictions equally.
        target_scale : float, default 100.0
            Scaling factor applied to (predictions - targets) before squaring. Since predictions and
            targets are ratio-space values (Phase 1.1; e.g. ~1.0 +/- a few percent), the raw MSE lives
            in the 1e-6 float-noise range and produces gradients close to Adam's eps=1e-9. This scaling
            is a constant factor (target_scale ** 2) on the MSE -- it does not change relative loss
            comparisons (early stopping's strict '<', ReduceLROnPlateau's scale-invariant relative
            threshold_mode) -- but it lifts logged/filename losses and gradients into a readable range.
            This scaling must live only here, inside the loss -- never applied to the data/model
            outputs/HitRateMetric, which all remain in unscaled ratio space.
        """
        super().__init__()
        self.target_scale = target_scale
        # convert once here (not every forward call) and .to(device) below in forward -- this also
        # fixes a latent bug in the old code, which called the legacy `torch.Tensor(data, device=...)`
        # constructor every forward pass; that constructor rejects non-CPU devices and would have
        # crashed the moment use_mps_if_available=True or CUDA was used.
        self.step_weights = None if step_weights is None else torch.tensor(step_weights, dtype=torch.float32)

    def forward(self, predictions, targets):
        # predictions and target shape: [batch_size, n_steps]
        # convert to tensor dtype:
        if not isinstance(predictions, torch.Tensor): predictions = torch.tensor(predictions)
        if not isinstance(targets, torch.Tensor): targets = torch.tensor(targets)
        # scale ratio-space difference up before squaring -- mathematically equivalent to
        # ((p - 1) * target_scale - (t - 1) * target_scale) == (p - t) * target_scale:
        scaled_diff = (predictions - targets) * self.target_scale
        losses = scaled_diff ** 2
        # calculate loss:
        if self.step_weights is None:  # equal weighting
            return torch.mean(losses)  # MSE formula
        else:  # weighted loss
            weighted_losses = losses * self.step_weights.to(losses.device)  # calculate weighted loss tensor
            return torch.mean(weighted_losses)


class DirectionalWeightedMSELoss(WeightedMSELoss):
    """
    WeightedMSELoss plus a hinge-style directional-agreement penalty (training use only).

    In ratio space (per-window normalisation, reference == 1.0), the penalty for each element is
        relu( -((p - 1) * target_scale) * ((t - 1) * target_scale) )
    -- exactly zero when prediction and target move in the same direction (or either is flat),
    and growing with the product of the disagreeing magnitudes. It directly optimises the property
    the trading agent consumes (direction of potential), which plain MSE only rewards as an
    emergent side effect (MSE is minimised near the unconditional mean -> 'timid' predictions).

    NEVER use this for validation, early stopping, best-checkpoint selection, or anything compared
    against the naive-baseline diagnostics (NNPredictor.naive_loss_val / naive_hit_rate_val):
    the penalty is trivially zero for the naive 'no change' prediction (sign(1-1) == 0), so a
    metric that included it would make the naive baseline look artificially unbeatable on that
    term. See PHASE2_IMPLEMENTATION_AGENDA.md section 3f.

    The penalty is applied in the same target_scale units as the parent MSE. PHASE2 3f's original
    snippet used unscaled ratio space, which -- against the post-Phase-1 target_scale=100 loss --
    would have required lambda_dir ~ 1e3..1e5 to matter; scaling both terms keeps lambda_dir ~
    O(0.1..few) interpretable relative to the MSE term (Stage B agenda 1b).

    Phase 2 note: RecencyWeightedMSELoss (per-sample recency weights, 3-argument forward) should
    subclass THIS class when it is implemented, so the two loss features compose.
    """
    def __init__(self, step_weights=None, target_scale: float = 100.0, lambda_dir: float = 0.0):
        super().__init__(step_weights=step_weights, target_scale=target_scale)
        self.lambda_dir = lambda_dir

    def forward(self, predictions, targets):
        mse = super().forward(predictions, targets)
        if self.lambda_dir == 0:
            return mse
        if not isinstance(predictions, torch.Tensor): predictions = torch.tensor(predictions)
        if not isinstance(targets, torch.Tensor): targets = torch.tensor(targets)
        # scaled moves relative to the ratio-space reference 1.0 -- same target_scale convention
        # as the parent MSE, so lambda_dir ~ O(0.1..few) is meaningful relative to the MSE term:
        pred_move = (predictions - 1.0) * self.target_scale
        target_move = (targets - 1.0) * self.target_scale
        penalty = torch.relu(-pred_move * target_move)          # (B, S); zero on sign agreement
        if self.step_weights is not None:                        # same per-step emphasis as the MSE
            penalty = penalty * self.step_weights.to(penalty.device)
        return mse + self.lambda_dir * torch.mean(penalty)


class DirectionBCEWeightedMSELoss(WeightedMSELoss):
    """
    WeightedMSELoss on the regression outputs + lambda_cls * class-balanced BCE on a separate
    direction logit (final-step direction, label = target_final > 1). Unlike the retired
    DirectionalWeightedMSELoss hinge (which is a function of the regression output and is
    minimised by relocating a constant -- see DIRECTION_SIGNAL_INVESTIGATION.md F5), the BCE
    term acts on a dedicated head and is NOT minimised by any constant logit when pos_weight
    balances the classes: the balanced-BCE optimum for a no-signal model is p=0.5 with zero
    gradient only at the balanced prior, and any input-dependent improvement strictly reduces it.

    pos_weight = n_neg / n_pos computed on the TRAINING labels only (leakage discipline) and
    passed in by the caller (NNPredictor.train_loss_criterion), never computed here (loss stays
    stateless).

    Scale note (the lambda_dir lesson from Stage B 1b, applied): BCE lives at ~0.69 while the
    scaled MSE lives at ~0.2 (b) to ~17 (d3) -- a single lambda_cls value has category-dependent
    relative strength. Deliberately NOT normalised inside the loss (keeps it stateless/simple);
    lambda_cls is swept per category (§7) and recorded. lambda_cls large is safe by construction:
    it can only starve the (already-collapsed) magnitude term, never reward a trivial direction output.

    Composition note (Phase 2): RecencyWeightedMSELoss should be re-based onto this class when it
    lands (MRO: Recency(DirectionBCE(WeightedMSE))), per-sample weights multiplying BOTH terms.

    magnitude_weight (ARCHITECTURE_IMPROVEMENT_PROPOSAL.md §5 / P4): scales the MSE term, default 1.0
    (byte-identical to pre-P4 behaviour -- multiplying by exactly 1.0 is an IEEE-754 no-op). Set to 0.0
    for the "pure classification" research probe (removes F5's mean-attractor entirely rather than
    merely outweighing it) -- abandons the magnitude output, so a winner here is a product-design
    question (the RL env's potential contract needs it), not a deployable config on its own.
    """
    def __init__(self, step_weights=None, target_scale: float = 100.0,
                 lambda_cls: float = 0.0, pos_weight: float = 1.0, magnitude_weight: float = 1.0):
        super().__init__(step_weights=step_weights, target_scale=target_scale)
        self.lambda_cls = lambda_cls
        self.pos_weight = float(pos_weight)
        self.magnitude_weight = float(magnitude_weight)
        self.bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], dtype=torch.float32))

    def forward(self, predictions, targets, direction_logits=None):
        mse = self.magnitude_weight * super().forward(predictions, targets)
        if self.lambda_cls == 0 or direction_logits is None:
            return mse
        if not isinstance(targets, torch.Tensor): targets = torch.tensor(targets)
        labels = (targets[:, -1] > 1.0).float().to(direction_logits.device)
        # keep the BCE's pos_weight buffer on the logits' device (CPU by default here); makes the
        # composed loss MPS/CUDA-safe without changing the CPU-path numerics used in verification:
        self.bce = self.bce.to(direction_logits.device)
        return mse + self.lambda_cls * self.bce(direction_logits, labels)


# §1b: floor added inside the log-std vol target so an all-flat forecast window (std exactly 0 ->
# log(0) = -inf) maps to a finite log(eps) ~= -9.2 instead. Pinned as a module constant, not a
# tunable. evaluation.realized_vol_target's default MUST mirror this value (the numpy twin is a
# duplicate because evaluation.py is torch-free by convention -- guarded by the §5.2 equality test).
VOL_TARGET_EPS = 1e-4


class VolatilityAuxWeightedMSELoss(DirectionBCEWeightedMSELoss):
    """
    DirectionBCEWeightedMSELoss (WeightedMSE + lambda_cls*BCE) plus lambda_vol * MSE on an auxiliary
    realized-volatility head: total = MSE + lambda_cls*BCE + lambda_vol*MSE_vol.

    The vol target is derived in-forward from the ratio-space regression targets alone (no extra
    dataset tensor, no state): the log-std of the forecast horizon's step log-returns, with the
    implicit step-0 anchor log(1.0) = 0 (Phase-1 per-window normalisation makes the window's last
    observed price exactly 1.0). This gives the shared encoder a reliably learnable input-dependent
    gradient (vol clustering), the anti-atrophy mechanism of ARCHITECTURE_IMPROVEMENT_PROPOSAL.md §4.

    Stateless: unlike the BCE's pos_weight, a real-valued MSE target has no pos_weight-style
    degenerate constant optimum -- the vol head's own bias absorbs the unconditional mean log-std
    within a few gradient steps, so no train-set statistic is passed in. Deliberately NOT
    scale-normalised inside the loss (the lambda_cls scale-note convention, §1b); lambda_vol is swept
    per category ({1, 4}), never normalised here.

    step_weights do NOT apply to the vol term: it is a per-sample scalar (one log-std per window), not
    a per-forecast-step quantity, so there is no step axis to weight.

    Composition note: when RecencyWeightedMSELoss lands it should re-base onto THIS class
    (MRO: Recency(VolAux(DirectionBCE(WeightedMSE)))), per-sample weights multiplying all terms.

    Parameters
    ----------
    step_weights, target_scale, lambda_cls, pos_weight, magnitude_weight
        Forwarded to DirectionBCEWeightedMSELoss unchanged.
    lambda_vol : float, default 0.0
        Weight on the auxiliary vol MSE term. 0 -> pure parent behaviour (byte-identical).
    vol_eps : float, default VOL_TARGET_EPS
        Floor added before the log in the vol target (§1b). Mirrors evaluation.realized_vol_target.
    """
    def __init__(self, step_weights=None, target_scale: float = 100.0,
                 lambda_cls: float = 0.0, pos_weight: float = 1.0, magnitude_weight: float = 1.0,
                 lambda_vol: float = 0.0, vol_eps: float = VOL_TARGET_EPS):
        super().__init__(step_weights=step_weights, target_scale=target_scale,
                         lambda_cls=lambda_cls, pos_weight=pos_weight, magnitude_weight=magnitude_weight)
        self.lambda_vol = lambda_vol
        self.vol_eps = float(vol_eps)

    def forward(self, predictions, targets, direction_logits=None, vol_predictions=None):
        composed = super().forward(predictions, targets, direction_logits=direction_logits)
        if self.lambda_vol == 0 or vol_predictions is None:
            return composed
        if not isinstance(targets, torch.Tensor): targets = torch.tensor(targets)
        # log-std of the FH step log-returns; prepend a zero column == log(anchor ratio 1.0) so the
        # first step's log-return is measured against the window's own last price (§1a); unbiased=False
        # == numpy ddof=0 so the torch and numpy twins agree bit-for-bit (§5.2 duplication guard):
        log_y = torch.log(targets.to(vol_predictions.device))
        step_log_returns = torch.diff(log_y, dim=1, prepend=torch.zeros_like(log_y[:, :1]))
        vol_target = torch.log(step_log_returns.std(dim=1, unbiased=False) + self.vol_eps)
        return composed + self.lambda_vol * torch.mean((vol_predictions - vol_target) ** 2)