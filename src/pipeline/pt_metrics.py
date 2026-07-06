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