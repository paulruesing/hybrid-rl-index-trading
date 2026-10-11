import pandas as pd
import numpy as np
from typing import Literal, Union, Tuple
import re
import copy
import time
import json
from pathlib import Path

from sympy import print_python
from tqdm import tqdm
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from itertools import product

from datetime import datetime
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

import src.utils.file_management as filemgmt
import src.pipeline.preprocessing as preprocessing
import src.pipeline.pt_metrics as metrics
import src.pipeline.evaluation as evaluation
from src.pipeline.preprocessing import StockPriceDataManager


class TimeSeriesDataset(Dataset):
    """ Time-series dataset class based on torch.utils.data.Dataset compatible torch.utils.data.DataLoader """
    def __init__(self,
                 x: Union[pd.DataFrame, pd.Series, np.ndarray],
                 y: Union[pd.Series, pd.Series, np.ndarray],
                 verbose=False):
        # convert values to numpy if necessary:
        if isinstance(x, (pd.Series, pd.DataFrame)):
            x = x.to_numpy()
        if isinstance(y, (pd.Series, pd.DataFrame)):
            y = y.to_numpy()

        # expand tensor for LSTM input w. shape (batch, sequence_length, input_size):
        if x.ndim == 2:                # legacy single-feature input -> add the feature axis (unchanged path)
            x = np.expand_dims(x, 2)   # multi-feature x arrives as (n, RW, F) and is passed through as-is

        # sanity check:
        if x.shape[0] != y.shape[0]: raise ValueError("Mismatched number of samples.")

        # save values:
        self.x = x.astype(np.float32)
        self.y = y.astype(np.float32)

        # information:
        if verbose: print(f"Dataset Shape: {self.x.shape}, {self.y.shape}")

    # necessary operators:
    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


class TransformerModel(nn.Module):
    """
    Encoder-decoder Transformer with learnable positional encodings, learnable BOS start token,
    autoregressive multi-step decoding with optional teacher forcing, and an optional mean-pooled
    direction-classification head (DIRECTION_SIGNAL_INVESTIGATION.md §4b, ported per
    TRANSFORMER_DIRECTION_HEAD_AGENDA.md §4b-T).

    Parameters
    ----------
    input_size : int, default=1
        Number of features per input time step.
    hidden_layer_size : int, default=256
        Hidden size of transformer embeddings.
    num_layers : int, default=2
        Number of transformer encoder and decoder layers.
    n_forecast_steps : int, default=1
        Number of steps to forecast (output sequence length).
    dropout : float, default=0.2
        Dropout rate inside transformer layers.
    n_heads : int, default=8
        Number of attention heads in transformer.
        hidden_layer_size needs to be divisible by n_heads!
    max_seq_len : int, default=100
        Maximum sequence length expected (for positional encoding).
    init_weights : bool, default=True
        Whether to initialize weights manually.
    use_start_token : bool, default=True
        Whether to utilise a learnable BOS token. If False, uses last time-step of encoder output.
    use_direction_head : bool, default=False
        Whether to add a second logit output (DIRECTION_SIGNAL_INVESTIGATION.md §4b): a direction-
        classification head fed by the mean-pooled encoder output (computed before the autoregressive
        decode loop, hence structurally independent of prediction feedback and teacher forcing) rather
        than the recursive magnitude rollout -- the mechanism intended to decouple direction learning
        from the magnitude path's collapse (F1/F5). Only read via
        ``forward(..., return_direction_logits=True)``.
    """
    def __init__(self,
                 input_size: int = 1,
                 hidden_layer_size: int = 256,
                 num_layers: int = 6,
                 n_forecast_steps: int = 1,
                 dropout: float = 0.2,
                 n_heads: int = 8,
                 max_seq_len: int = 100,
                 init_weights: bool = True,
                 use_start_token: bool = True,
                 use_direction_head: bool = False,
                 input_representation: Literal['ratio', 'returns'] = 'ratio',
                 ):
        super().__init__()
        self.hidden_layer_size = hidden_layer_size
        self.n_forecast_steps = n_forecast_steps
        self.n_heads = n_heads
        self.max_seq_len = max_seq_len
        # space the input window lives in ('ratio' vs 'returns'); governs the decoder-feedback space
        # conversion (§2, P1). 'ratio' keeps legacy behaviour byte-identical.
        self.input_representation = input_representation

        # linear pre-transformer layer
        #   for input_size=1 this is indeed necessary, because otherwise it would lead to a embedding dimension of 1,
        #   which would break the core mechanism of how transformer learn and represent information
        #   all the power of multi-head attention (based on single heads for part of the embedding and scalar multiplication)
        #   would be lost, layer_norm and linear layers become ineffective, gradients could fastly explode or vanish.
        self.linear_1 = nn.Linear(in_features=input_size, out_features=hidden_layer_size)
        self.relu = nn.ReLU()

        # decoder-feedback values (ground truth / previous prediction) are always 1-dim price scalars,
        # while linear_1 embeds input_size-dim encoder steps; they only coincide when input_size == 1.
        # None (the input_size == 1 case) keeps legacy checkpoints and RNG consumption byte-identical:
        self.decoder_value_projection = nn.Linear(1, hidden_layer_size) if input_size > 1 else None

        # transformer input features (embedding dimension)
        self.d_model = hidden_layer_size
        if self.d_model % n_heads != 0:
            print("Embedding dimension needs to be divisible by n_heads.")
            print(f"Choosing n_heads as emb_dim.")
            self.n_heads = self.d_model

        # Learnable positional encoding parameter:
        self.encoder_positional_encoding = nn.Parameter(torch.zeros(1,  # shape 1 allows broadcasting to all batches
                                                            max_seq_len, self.d_model))
        self.decoder_positional_encoding = nn.Parameter(torch.zeros(1, n_forecast_steps, self.d_model))

        # specify encoder layers:
        encoder_layer = nn.TransformerEncoderLayer(d_model=self.d_model,
                                                   nhead=self.n_heads,
                                                   dim_feedforward=hidden_layer_size,
                                                   dropout=dropout,
                                                   batch_first=True,  # then input is (batch_size, sequence_length, d_model)
                                                   )
        # stack encoder layers:
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers,
                                                         enable_nested_tensor=(n_heads % 2 == 0),  # only allowed if n_heads is even
                                                         )

        self.use_start_token = use_start_token
        if self.use_start_token:  # eventually initialise start token:
            self.start_token = nn.Parameter(torch.zeros(1, 1, self.d_model))

        # specify decoder layers:
        decoder_layer = nn.TransformerDecoderLayer(d_model=self.d_model,
                                                   nhead=self.n_heads,
                                                   dim_feedforward=hidden_layer_size,
                                                   dropout=dropout,
                                                   batch_first=True,  # then input is (batch_size, sequence_length, d_model)
                                                   )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers,
                                                         # enable_nested_tensor=(n_heads % 2 == 0),  # only allowed if n_heads is even
                                                         )

        # final output projection to one feature per forecast step:
        # linear layer is applied to last dimension of input tensor (that is: d_model)
        self.output_projection = nn.Linear(in_features=self.d_model, out_features=1)

        # optional direction-classification head (DIRECTION_SIGNAL_INVESTIGATION.md §4b, ported per
        # TRANSFORMER_DIRECTION_HEAD_AGENDA.md §1): fed by mean-pooled encoder output (B, d_model).
        # Constructed before init_weights() so its self.apply(_init_fn) Xavier-inits it like every
        # other nn.Linear:
        self.use_direction_head = use_direction_head
        self.direction_head = nn.Linear(self.d_model, 1) if use_direction_head else None

        if init_weights:
            self.init_weights()

    def init_weights(self, std_dev: float = .05):
        """
        Initialize model weights and biases.

        - Linear and Conv1d layers: Xavier uniform for weights, zero for biases.
        - LayerNorm: Ones for weights, zeros for biases.
        - Positional encodings: Normal distribution with mean=0, std=0.01.
        """
        def _init_fn(module):
            if isinstance(module, (nn.Linear, nn.Conv1d)):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)
            elif isinstance(module, nn.LayerNorm):
                nn.init.constant_(module.weight, 1.0)
                nn.init.constant_(module.bias, 0.0)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.padding_idx is not None:
                    nn.init.constant_(module.weight[module.padding_idx], 0.0)

        self.apply(_init_fn)

        # Positional encodings initialized separately
        nn.init.normal_(self.encoder_positional_encoding, mean=0.0, std=std_dev)
        nn.init.normal_(self.decoder_positional_encoding, mean=0.0, std=std_dev)

        if self.use_start_token:  # eventually initialise decoder start token
            nn.init.normal_(self.start_token, mean=0.0, std=std_dev)  # optional initialization

        self.print_weights(only_check_extrema=True)

    def forward(self, x: torch.Tensor, y: torch.Tensor = None, teacher_forcing_ratio: float = 0.5,
                return_direction_logits: bool = False) -> torch.Tensor:
        """
        Forward pass of the model.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (batch_size, seq_len, d_model).
        y : torch.Tensor, optional
            Target tensor of shape (batch_size, seq_len, d_model). Necessary for teacher forcing.
        teacher_forcing_ratio : float, default 0.5
            probability for feeding ground truth as decoder input instead of previous prediction.
            accelerates convergence and stablises training.
        return_direction_logits : bool, default=False
            If True, also return the direction-classification head's logit (§4b), computed from the
            mean-pooled encoder output (before the autoregressive decode loop) -- NOT from the
            (possibly collapsed) recursive magnitude rollout. Default False keeps every existing call
            site (predict(), run_epoch, legacy checkpoints) byte-identical.

        Returns
        -------
        torch.Tensor, or tuple of (torch.Tensor, torch.Tensor) if return_direction_logits
            Predictions of shape (batch_size, n_forecast_steps); if return_direction_logits, also the
            direction logit tensor of shape (batch_size,).
        """
        batch_size = x.size(0)

        # apply pre transformer fully connected layer:
        x = self.relu(self.linear_1(x))

        ###### Encoder Part ######
        # x dimension is (batch_size, sequence_length, d_model)
        # with d_model = hidden_layer_size
        seq_len = x.size(1)
        if seq_len > self.max_seq_len:
            raise ValueError(f"Input sequence length {seq_len} exceeds max_seq_len {self.max_seq_len}")

        # add positional encoding (slice to sequence length)
        x = x + self.encoder_positional_encoding[:, :seq_len, :]

        # transformer input still has dimensions (batch_size, sequence_length, d_model)
        encoder_output = self.transformer_encoder(x)
        # output dimension is identical

        # §1 (agenda): pool the encoder sequence into the head's feature vector HERE -- before the
        # decoder/BOS/teacher-forcing/autoregressive machinery below, so the direction logit is
        # independent of the recursive magnitude rollout by construction (the Transformer analog of
        # LSTMModel.forward's output_sequence_ind == 0 stash; here the decode loop cannot even reach
        # encoder_output, a strictly stronger guarantee). Do not move this into the loop or derive it
        # from out/decoder_input -- that would silently break the timing guarantee (§2b).
        if return_direction_logits:
            direction_features = encoder_output.mean(dim=1)          # (B, seq_len, d_model) -> (B, d_model)

        ###### Decoder Part ######
        if self.use_start_token:  # utilise learnable BOS token:
            decoder_input = self.start_token.repeat(batch_size, 1, 1)
            # .repeat duplicates a tensor
        else:  # initialise decoder_input that then gets auto-regressively extended along dimension 1
            # BUG(R3): this slices the batch dimension ([:-1]), not the sequence dimension -- should be
            # encoder_output[:, -1:, :]. Only triggers when use_start_token=False (default is True).
            # Out of scope for Phase 1; belongs to the deferred R3 Transformer audit.
            decoder_input = encoder_output[: -1:, :]  # use last encoder features as starting point
        # dimension of decoder_input in both cases is (batch_size, 1, d_model)

        ''' alternative: zero-initialisation (didn't work well)
        # during the process the decoder leverages the encoder_output as context (memory)
        decoder_input = torch.zeros(batch_size,
                                    1,  # this dimension grows during the loop below
                                    self.d_model).to(x.device)
        '''

        # initialise empty tensor for outputs:
        outputs = torch.empty(size=(batch_size, self.n_forecast_steps), device=x.device, dtype=x.dtype)

        # iterative auto-regressive prediction:
        for output_sequence_ind in range(self.n_forecast_steps):
            # target is the output sequence, which is build step-by-step
            tgt = decoder_input + self.decoder_positional_encoding[:, :decoder_input.size(1), :]  # incorporate positional encoding

            # causal mask to prevent peeking at future tokens:
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(sz=tgt.size(1)).to(x.device)

            # run decoder:
            out = self.transformer_decoder(tgt,
                                           memory=encoder_output,  # leverage encoder_output, available through cross-attention layers
                                           tgt_mask=tgt_mask,  # use causal mask
                                           )

            # derive prediction:
            next_step = self.output_projection(out[:, -1:, :])  # predict next value based on last output_projection of output time-step

            # remove trailing singleton dimension -> size: (batch_size, 1)
            # and add to outputs
            outputs[:, output_sequence_ind] = next_step.squeeze(-1).squeeze(-1)  # save to outputs

            # Update decoder_input:
            #   decoder-feedback values are 1-dim price scalars; linear_1 only fits them when
            #   input_size == 1. For multi-feature models use the dedicated 1->d_model projection
            #   (getattr-with-default falls back to linear_1 for legacy/single-feature, §1.2.3):
            proj = getattr(self, 'decoder_value_projection', None) or self.linear_1
            # §2 (P1): decoder-feedback values (ground truth Y and previous prediction) are ratio-space
            # (~1.0); under 'returns' the encoder window is np.diff(ratio) * 100 (~0). Convert the fed-
            # back ratio into the implied step-return before projecting, so decoder inputs share the
            # encoder's space. Both ground_truth and next_step are (B, 1, 1) here; the previous ratio
            # (y[:, i-1:i] / outputs[:, i-1:i], each unsqueezed to (B, 1, 1)) subtracts cleanly, keeping
            # the exact shape proj expects. Anchor at i == 0: previous ratio is 1.0 (per-window
            # normalisation). 'ratio' takes the untouched legacy path.
            returns_space = getattr(self, 'input_representation', 'ratio') == 'returns'
            i = output_sequence_ind
            #   if y is provided and with teacher_forcing_ratio probability: use actual ground_truth
            if y is not None and torch.rand(1).item() < teacher_forcing_ratio:
                ground_truth = y[:, i:i + 1].unsqueeze(-1)                          # (B, 1, 1), ratio-space
                if returns_space:
                    prev_ratio_gt = y[:, i - 1:i].unsqueeze(-1) if i > 0 else torch.ones_like(ground_truth)
                    ground_truth = (ground_truth - prev_ratio_gt) * 100.0          # (B, 1, 1), returns-space
                # the decoder expects d_model dimensionality, hence upscale next_input with linear layer:
                next_input = proj(ground_truth)
            #   else: use last prediction
            else:
                # analogously:
                feedback = next_step                                               # (B, 1, 1), ratio-space
                if returns_space:
                    prev_ratio_pred = outputs[:, i - 1:i].unsqueeze(-1) if i > 0 else torch.ones_like(next_step)
                    feedback = (next_step - prev_ratio_pred) * 100.0               # (B, 1, 1), returns-space
                next_input = proj(feedback)
            decoder_input = torch.cat([decoder_input, next_input], dim=1)  # concatenate along dimension 1

        if return_direction_logits:
            # getattr-with-default: Transformer .pt files pickled before this attribute existed have no
            # `direction_head` submodule; nn.Module.__getattr__ raises AttributeError on plain attribute
            # access, which would crash every legacy checkpoint the moment return_direction_logits=True
            # was requested (same guard as LSTMModel.forward):
            head = getattr(self, 'direction_head', None)
            if head is None:
                raise RuntimeError("Model has no direction head (use_direction_head=False or legacy checkpoint).")
            return outputs, head(direction_features).squeeze(-1)      # ((B, n_forecast_steps), (B,))
        return outputs  # (batch_size, n_forecast_steps)

    def run_epoch(self, dataloader, optimiser, device='cpu', loss_criterion=nn.MSELoss(),
                  is_training=False, teacher_forcing_ratio: float = 0.5, clip_grad_max_norm: float = 1000.0):
        """
        Run one epoch of training or validation.

        Parameters
        ----------
        dataloader : torch.utils.data.DataLoader
            DataLoader providing batches of (inputs, targets).
        optimiser : torch.optim.Optimizer
            Optimizer to update model parameters during training.
        device : str or torch.device, default 'cpu'
            Device on which to run computations.
        loss_criterion : torch.nn.Module, default nn.MSELoss()
            Loss function to compute training/validation loss.
        is_training : bool, default False
            Whether to perform training (True) or evaluation (False).
        teacher_forcing_ratio : float, default 0.5
            probability for feeding ground truth as decoder input instead of previous prediction.
            accelerates convergence and stabilises training.
        clip_grad_max_norm : float, default 1000.0
            Maximum gradient norm for gradient clipping (only applied while training). Empirically
            diagnosed on the c1 preset with WeightedMSELoss's (ratio-1)*100 scaling (Phase 1.1/1.6):
            pre-clip gradient norms for this recursive multi-step architecture routinely sit in the
            hundreds (occasionally spiking into the tens of thousands during early epochs). A small
            max_norm like 1.0 clips essentially every batch, turning it into a de-facto learning-rate
            cap rather than a spike safety-net; 1000.0 clips only a small minority of batches (~2-3%
            observed) while still catching genuine early-training blowups.

        Returns
        -------
        tuple
            Tuple containing:
            - epoch_loss (float): Batch-averaged loss across the epoch.
            - lr (float): Current learning rate of the optimizer.
        """
        epoch_loss = 0
        self.train() if is_training else self.eval()

        # §4.3 hard guard (NOT optional): the vol head is LSTM-only. VolatilityAuxWeightedMSELoss
        # defaults vol_predictions=None, so without this raise the lambda_vol term would be SILENTLY
        # INERT on the Transformer -- a sweep would record lambda_vol cells that actually trained the
        # control, the worst possible failure mode. lambda_vol==0 (the default) is unaffected.
        if (isinstance(loss_criterion, metrics.VolatilityAuxWeightedMSELoss)
                and loss_criterion.lambda_vol > 0):
            raise NotImplementedError("Volatility-auxiliary head is not implemented for "
                                      "TransformerModel (VOLATILITY_AUXILIARY_HEAD_AGENDA.md; LSTM-only for now).")

        for idx, (x, y) in enumerate(dataloader):
            if is_training: optimiser.zero_grad()

            x = x.to(device)
            y = y.to(device)

            # the criterion decides the forward path (§4b): a composed DirectionBCEWeightedMSELoss
            # needs the direction logit alongside the regression output; every other criterion uses
            # the unchanged single-output forward, so legacy behaviour is untouched. Teacher forcing
            # is plumbed identically in both branches (validation passes 0, and the logit is pooled
            # pre-loop so teacher forcing cannot influence it either way, §2b):
            if isinstance(loss_criterion, metrics.DirectionBCEWeightedMSELoss):
                out, logits = self(x, y, teacher_forcing_ratio if is_training else 0, return_direction_logits=True)
                loss = loss_criterion(out.contiguous(), y.contiguous(), direction_logits=logits)
            else:
                out = self(x, y, teacher_forcing_ratio if is_training else 0)
                loss = loss_criterion(out.contiguous(), y.contiguous())

            if is_training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=clip_grad_max_norm)
                optimiser.step()

            epoch_loss += loss.detach().item()

        n_batches = len(dataloader)
        lr = optimiser.param_groups[0]['lr']
        return epoch_loss / max(n_batches, 1), lr

    def predict(self, dataloader, device='cpu', return_direction_logits: bool = False):
        """
        Generate predictions for all samples in the dataloader.

        Parameters
        ----------
        dataloader : torch.utils.data.DataLoader
            DataLoader providing batches of inputs (and optionally targets).
        device : str or torch.device, default 'cpu'
            Device on which to run computations.
        return_direction_logits : bool, default False
            If True, also return the direction-classification head's per-sample logit (§4b). Default
            False preserves the exact old return type/behaviour for every existing call site.

        Returns
        -------
        numpy.ndarray, or tuple of (numpy.ndarray, numpy.ndarray) if return_direction_logits
            Array of model predictions for all samples; if return_direction_logits, also the array
            of direction logits (same sample order).
        """
        self.eval()
        temp_loader = DataLoader(dataloader.dataset, batch_size=1, shuffle=False)

        with torch.no_grad():
            for idx, (x, y) in enumerate(tqdm(temp_loader, ncols=200)):
                x = x.to(device)
                # y stays absent at inference -> no teacher forcing; the logit is independent of it anyway (§2b):
                if return_direction_logits:
                    out, logits = self(x, return_direction_logits=True)
                    logits = logits.cpu().detach().numpy()
                else:
                    out = self(x)
                out = out.cpu().detach().numpy()
                if idx == 0:
                    predictions = np.array(out)
                    if return_direction_logits: direction_logits = np.array(logits)
                    continue
                predictions = np.concatenate((predictions, out))
                if return_direction_logits: direction_logits = np.concatenate((direction_logits, logits))

            if return_direction_logits:
                return predictions, direction_logits
            return predictions

    def print_weights(self, only_check_extrema=False):
        """ Sanity check. """
        for name, param in self.named_parameters():
            if only_check_extrema:
                if torch.isnan(param).any():
                    print(f"{name} contains NaN values! mean: {param.mean().item()}, std: {param.std().item()}")
                elif torch.isinf(param).any():
                    print(f"{name} contains Inf values! mean: {param.mean().item()}, std: {param.std().item()}")
            else:
                print(name, param.mean().item(), param.std().item())

    def print_gradients(self, only_check_extrema=False):
        """ Sanity check. """
        for name, param in self.named_parameters():
            if param.grad is not None:
                if only_check_extrema:
                    if torch.isnan(param.grad).any():
                        print(f"{name} contains NaN values! mean: {param.grad.mean().item()}, std: {param.grad.std().item()}")
                    elif torch.isinf(param.grad).any():
                        print(f"{name} contains Inf values! mean: {param.grad.mean().item()}, std: {param.grad.std().item()}")
                else:
                    print(name, param.grad.mean().item(), param.grad.std().item())


class LSTMModel(nn.Module):
    """
    LSTM model class based on torch.nn.Module.

    Parameters
    ----------
    input_size : int, default=1
        Number of features per input time step.
    hidden_layer_size : int, default=32
        Hidden size of LSTM layers.
    num_layers : int, default=2
        Number of stacked LSTM layers.
    n_forecast_steps : int, default=1
        Number of time steps to forecast. If greater than 1, predictions are recursively fed back as inputs.
    dropout : float, default=0.2
        Dropout rate applied between LSTM layers.
    use_pre_lstm_fc_layer : bool, default=False
        Whether to use a fully connected layer before LSTM to transform input features.
    use_final_hidden_state : bool, default=True
        Whether to use the final hidden state of all LSTM layers as output or last LSTM output step.
    use_hidden_states_across_forecast_steps : bool, default=True
        Whether to pass hidden and cell states across recursive forecast steps to reduce computation.
    use_direction_head : bool, default=False
        Whether to add a second logit output (DIRECTION_SIGNAL_INVESTIGATION.md §4b): a direction-
        classification head fed by the encoder state (the LSTM state after ingesting the input
        window, before any recursive prediction feedback) rather than the recursive magnitude
        rollout -- the mechanism intended to decouple direction learning from the magnitude path's
        collapse (F1/F5). Only read via ``forward(..., return_direction_logits=True)``.
    use_vol_head : bool, default=False
        Whether to add an auxiliary volatility-prediction head (VOLATILITY_AUXILIARY_HEAD_AGENDA.md;
        ARCHITECTURE_IMPROVEMENT_PROPOSAL.md §4): a second linear head predicting the realized
        log-std vol over the forecast horizon, fed by the SAME pre-recursive-feedback encoder state
        the direction head consumes. Gives the shared encoder a reliably learnable input-dependent
        gradient (anti-atrophy) that the ~nil-signal direction BCE could not. Only read via
        ``forward(..., return_vol_predictions=True)``.
    init_weights : bool, default=True
        Whether to initialize weights with custom initialization.
    """
    def __init__(self,
                 input_size=1,
                 hidden_layer_size=32,
                 num_layers=2,
                 n_forecast_steps=1,  # output sequence length
                 dropout=0.2,
                 use_pre_lstm_fc_layer=False,
                 use_final_hidden_state=True,
                 use_hidden_states_across_forecast_steps=True,
                 use_direction_head: bool = False,
                 use_vol_head: bool = False,
                 input_representation: Literal['ratio', 'returns'] = 'ratio',
                 init_weights=True):
        """
        Initialise the LSTM model.

        :param input_size: input size of the LSTM model.
        :param hidden_layer_size: hidden size of the LSTM model.
        :param num_layers: number of LSTM layers.
        :param n_forecast_steps: number of forecast steps. If not 1, outputs will be calculated recursively for each forecast step, i.e. while feeding back previous predictions into the network.
        :param input_representation: space the input window lives in ('ratio' = per-window-normalised
            price ratios, 'returns' = np.diff(ratio) * 100). Governs which space the recursive
            multi-step feedback value is converted into (§2, P1). 'ratio' keeps legacy behaviour
            byte-identical.
        """
        super().__init__()
        self.hidden_layer_size = hidden_layer_size
        self.use_pre_lstm_fc_layer = use_pre_lstm_fc_layer
        self.use_hidden_states_across_forecast_steps = use_hidden_states_across_forecast_steps
        self.n_forecast_steps = n_forecast_steps
        self.input_representation = input_representation

        # optional pre-lstm fully connected layer:
        self.linear_1 = nn.Linear(input_size,
                                  hidden_layer_size) if use_pre_lstm_fc_layer else None  # transform feature into size of lstm hidden layers
        self.relu = nn.ReLU() if use_pre_lstm_fc_layer else None  # non-linearity

        # lstm layers:
        self.lstm = nn.LSTM(hidden_layer_size if use_pre_lstm_fc_layer else 1, hidden_size=self.hidden_layer_size,
                            num_layers=num_layers,
                            batch_first=True,
                            dropout=dropout)  # batch first=True because our shape is (batch, seq, feature)
        # self.dropout = nn.Dropout(dropout)  # prevent overfitting, now is included in lstm

        self.use_final_hidden_state = use_final_hidden_state  # use lstm_out, else use h_n; see comments below in forward()

        # final fully connected layer:
        self.linear_2 = nn.Linear((num_layers if use_final_hidden_state else 1) * hidden_layer_size,
                                  1)  # transforms LSTM output into 1 price
        # when use_final_hidden_state, multiply with * num_layers to utilise all LSTM layer's final hidden states

        # optional direction-classification head (§4b): same in_features expression as linear_2,
        # since it is fed the identical encoder-state tensor (captured before recursive feedback):
        self.use_direction_head = use_direction_head
        self.direction_head = nn.Linear((num_layers if use_final_hidden_state else 1) * hidden_layer_size, 1) \
            if use_direction_head else None

        # optional volatility-auxiliary head: same in_features expression as linear_2/direction_head,
        # since it consumes the identical pre-recursive-feedback encoder-state tensor:
        self.use_vol_head = use_vol_head
        self.vol_head = nn.Linear((num_layers if use_final_hidden_state else 1) * hidden_layer_size, 1) \
            if use_vol_head else None

        if init_weights: self.init_weights()  # empirically accelerates convergence

    def init_weights(self):
        """
        Initialize model weights and biases.

        Weights for input-hidden connections are initialized with Kaiming normal initialization.
        Weights for hidden-hidden connections are initialized with orthogonal initialization.
        Biases are initialized to zero.

        Returns
        -------
        None
        """
        for name, param in self.named_parameters():  # iterate through weights and biases
            if 'bias' in name:  # bias zero initialisation: neutral starting point
                nn.init.constant_(param, 0.0)
            elif 'weight_ih' in name:  # input-hidden weights with He/Kaiming initialisation w. normal distribution: preserves gradient magnitude through ReLU activations
                nn.init.kaiming_normal_(param)
            elif 'weight_hh' in name:  # hidden-hidden weights with orthogonal matrix initialisation: maintains norm during sequence processing and helps prevent gradient issues
                nn.init.orthogonal_(param)

    def forward(self, x, return_direction_logits: bool = False, return_vol_predictions: bool = False):
        """
        Forward pass of the model.

        Recursively predicts `n_forecast_steps` future time steps.
        Optionally uses hidden and cell states across recursive steps to reduce computation.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (batch_size, seq_len, input_size).
        return_direction_logits : bool, default=False
            If True, also return the direction-classification head's logit (§4b), computed from the
            encoder state at the first forecast step (before any recursive prediction feedback) --
            NOT from the (possibly collapsed) recursive magnitude rollout. Default False keeps every
            existing call site (predict(), the RL env, legacy checkpoints) byte-identical.
        return_vol_predictions : bool, default=False
            If True, also return the volatility-auxiliary head's per-sample prediction, computed from
            the same pre-recursive-feedback encoder state as the direction head (§2). Default False.

        Returns
        -------
        torch.Tensor, or tuple
            Output tensor ``outputs`` of shape (batch_size, n_forecast_steps) is always first. A
            direction logit tensor (batch_size,) is appended iff ``return_direction_logits``, then a
            vol prediction tensor (batch_size,) iff ``return_vol_predictions`` -- so the return is
            ``outputs``, ``(outputs, logits)``, ``(outputs, vols)``, or ``(outputs, logits, vols)``
            in exactly that flag order.
        """
        batchsize = x.shape[0]

        outputs = torch.empty(size=(batchsize, self.n_forecast_steps), device=x.device,
                              dtype=x.dtype)  # initialise empty tensor for outputs

        # recursive prediction (taking into account previous predictions if n_forecast_steps > 1):
        if self.use_hidden_states_across_forecast_steps:
            h_n, c_n = None, None  # initialise hidden cell states that will be used across steps to reduce computational complexity
            # this is favourable, because otherwise the complete sequence is reprocessed each iteration
            # and LSTMs are designed to remember previous steps through hidden states
        for output_sequence_ind in range(self.n_forecast_steps):
            # integrate previous predictions into input:
            if output_sequence_ind > 0:
                i = output_sequence_ind
                # §2 (P1): predictions are always ratio-space (~1.0), but under 'returns' the input
                # window is np.diff(ratio) * 100 (~0). Feeding a raw ratio back injects a systematically
                # wrong "+1σ up-move" token. Convert the ratio prediction into the implied step-return
                # the window is expressed in. Anchor at i == 1: the window's own last raw value was
                # exactly 1.0 by Phase-1 per-window normalisation, so the "previous" ratio is 1.0.
                # 'ratio' takes the untouched legacy path (feedback already in the correct space).
                if getattr(self, 'input_representation', 'ratio') == 'returns':
                    if i == 1:
                        feedback_value = (outputs[:, 0] - 1.0) * 100.0
                    else:
                        feedback_value = (outputs[:, i - 1] - outputs[:, i - 2]) * 100.0
                else:
                    feedback_value = outputs[:, i - 1]

                if x.size(-1) == 1:  # legacy single-feature path, byte-identical (flat roll's one
                    #                  polluted slot is x[:, -1], overwritten on the next line):
                    x = torch.roll(x, shifts=-1)  # shift all inputs back by one time unit
                    x[:, -1] = torch.unsqueeze(feedback_value,
                                               1)  # replace most recent time step with last prediction
                else:  # multi-feature: roll TIME only (a flat roll would shift by one feature slot, §1.2.2)
                    x = torch.roll(x, shifts=-1, dims=1)
                    x[:, -1, 0] = feedback_value                       # price channel <- previous prediction
                    x[:, -1, 1:] = x[:, -2, 1:]                        # exogenous channels <- hold last observed value

            if self.use_pre_lstm_fc_layer:
                # layer 1:
                temp_x = self.linear_1(
                    x)  # we need to denote this as temp_x because we need the original input again in latter iterations
                # x = self.batch_norm(x)
                temp_x = self.relu(temp_x)
                # x.shape now is (batch, sequenth_length, features)
            else: temp_x = x

            # LSTM layer(s):
            if self.use_hidden_states_across_forecast_steps:
                # pass last hidden states again to lstm and compute only most recent step
                if h_n is None:  # first iteration
                    lstm_out, (h_n, c_n) = self.lstm(temp_x)  # compute first step and get hidden and cell states
                else:  # further iterations
                    lstm_out, (h_n, c_n) = self.lstm(temp_x[:, -1].unsqueeze(1), (
                    h_n, c_n))  # compute new information and leverage previous hidden and cell states
            else:
                lstm_out, (h_n, c_n) = self.lstm(temp_x)

            # which output to use?
            # - lstm_out contains **all hidden states for the last layer** for every time step, used for tasks requiring per-time-step predictions and **sequence forecasting**
            #       shape is (batchsize, sequence_length, features)
            # - h_n is a tensor containing the **final hidden state for each layer** in the sequence, used for initialing latter sequences, as summarisation for classification tasks or **one-step-forecasting**
            #       shape is (num_layers, batchsize, features)
            # - c_n is a tensor containing the **final cell state for each layer** in the sequence, used jointly with h_n for more complex forecasting purposes
            #       shape is (num_layers, batchsize, features)
            if self.use_final_hidden_state:
                # we utilise h_n because it aggregates states from all layers.
                # reshape final hidden state output from (num_layers, batchsize, features) to (batchsize, features) for consecutive linear layer:
                # permute rearranges the dimensions according to a specific order, -1 tells reshape to infer the correct size for that dimension
                temp_x = h_n.permute(1, 0, 2).reshape(batchsize, -1)  # here we flatten all layer outputs
            else:
                # we utilise lstm_out[:, -1, :]  which is the last time step of the final layer
                temp_x = lstm_out[:, -1, :]

            # §4a/§4b: stash the encoder representation at the FIRST forecast step, before any
            # recursive prediction feedback -- this is the "encoder state after ingesting the input
            # window" the direction head is fed from, deliberately NOT the (possibly collapsed)
            # recursive magnitude rollout of later steps:
            if output_sequence_ind == 0 and (return_direction_logits or return_vol_predictions):
                encoder_features = temp_x

            # layer 2:
            # x = self.dropout(x)  additional regularisation is spared here because happening inside LSTM
            predictions = self.linear_2(temp_x)
            outputs[:, output_sequence_ind] = predictions.squeeze(
                -1)  # return last column of all batches (equals predictions), squeeze removes dimensions with size 1

        if return_direction_logits or return_vol_predictions:
            # build the return tuple in flag order (outputs, [logits], [vols]). getattr-with-default:
            # checkpoints pickled before these attributes existed (every Stage A .pt file) have no
            # `direction_head`/`vol_head` submodule; nn.Module.__getattr__ raises AttributeError for a
            # missing submodule on plain attribute access, which would crash every legacy checkpoint
            # the moment the corresponding flag was requested -- raise a clean RuntimeError instead:
            result = (outputs,)
            if return_direction_logits:
                head = getattr(self, 'direction_head', None)
                if head is None:
                    raise RuntimeError("Model has no direction head (use_direction_head=False or legacy checkpoint).")
                result = result + (head(encoder_features).squeeze(-1),)
            if return_vol_predictions:
                vhead = getattr(self, 'vol_head', None)
                if vhead is None:
                    raise RuntimeError("Model has no vol head (use_vol_head=False or legacy checkpoint).")
                result = result + (vhead(encoder_features).squeeze(-1),)
            return result
        # outputs is already exactly (batchsize, n_forecast_steps) by construction (L538) -- no
        # trailing singleton dimension to remove. A now-removed `.squeeze(-1)` here used to also
        # collapse the *forecast_horizon* dim itself whenever n_forecast_steps == 1, silently
        # flattening predictions to 1D and breaking every downstream `[:, -1]` (HitRateMetric etc.).
        return outputs

    def run_epoch(self, dataloader, optimiser, device='cpu', loss_criterion=nn.MSELoss(), is_training=False,
                 clip_grad_max_norm: float = 1000.0):
        """
        Run one epoch of training or validation.

        Parameters
        ----------
        dataloader : torch.utils.data.DataLoader
            DataLoader providing batches of (inputs, targets).
        optimiser : torch.optim.Optimizer
            Optimizer to update model parameters during training.
        device : str or torch.device, default 'cpu'
            Device on which to run computations.
        loss_criterion : torch.nn.Module, default nn.MSELoss()
            Loss function to compute training/validation loss.
        is_training : bool, default False
            Whether to perform training (True) or evaluation (False).
        clip_grad_max_norm : float, default 1000.0
            Maximum gradient norm for gradient clipping (only applied while training). Empirically
            diagnosed on the c1 preset with WeightedMSELoss's (ratio-1)*100 scaling (Phase 1.1/1.6):
            pre-clip gradient norms for this recursive multi-step architecture routinely sit in the
            hundreds (occasionally spiking into the tens of thousands during early epochs). A small
            max_norm like 1.0 clips essentially every batch, turning it into a de-facto learning-rate
            cap rather than a spike safety-net; 1000.0 clips only a small minority of batches (~2-3%
            observed) while still catching genuine early-training blowups.

        Returns
        -------
        tuple
            Tuple containing:
            - epoch_loss (float): Batch-averaged loss across the epoch.
            - lr (float): Current learning rate of the optimizer.
        """
        epoch_loss = 0
        self.train() if is_training else self.eval()

        # iterate through dataset's batches via provided dataloader instance:
        for idx, (x, y) in enumerate(dataloader):
            if is_training: optimiser.zero_grad()  # reset all gradients for next training step

            # move tensors to correct device:
            x = x.to(device)
            y = y.to(device)

            # compute output and loss: the criterion decides the forward path. Flag-driven dispatch
            # (NOT a bare isinstance): VolatilityAuxWeightedMSELoss SUBCLASSES DirectionBCEWeightedMSELoss,
            # so a plain isinstance(DirectionBCE) check would take the direction-logits path even at
            # lambda_cls==0 and crash on the (unbuilt) direction head. Ask each head only when its own
            # lambda is active; both off -> unchanged single-output forward, so legacy behaviour is
            # untouched (the pipeline only builds DirectionBCE with lambda_cls>0, so needs_logits
            # reproduces the old branch exactly -- the lambda_cls>0 term is defensive tightening):
            needs_logits = (isinstance(loss_criterion, metrics.DirectionBCEWeightedMSELoss)
                            and loss_criterion.lambda_cls > 0)
            needs_vol = (isinstance(loss_criterion, metrics.VolatilityAuxWeightedMSELoss)
                         and loss_criterion.lambda_vol > 0)
            if needs_logits or needs_vol:
                result = self(x, return_direction_logits=needs_logits, return_vol_predictions=needs_vol)
                out, extra, i = result[0], {}, 1
                if needs_logits: extra['direction_logits'] = result[i]; i += 1
                if needs_vol: extra['vol_predictions'] = result[i]
                loss = loss_criterion(out.contiguous(), y.contiguous(), **extra)
            else:
                out = self(x)
                loss = loss_criterion(out.contiguous(),
                                      y.contiguous())  # enforces the tensors to be stored in a contiguous memory block

            if is_training:
                loss.backward()  # backpropagation, traverses computational graph in reverse applying the chain rule to compute gradients
                torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=clip_grad_max_norm)  # spike safety-net, sits between backward() and step()
                optimiser.step()  # optimise weights

            epoch_loss += loss.detach().item()  # accumulated per-batch (element-averaged) losses; divided by n_batches below for a batch-averaged epoch loss

        # learning rate:
        lr = optimiser.param_groups[0]['lr']

        n_batches = len(dataloader)
        return epoch_loss / max(n_batches, 1), lr

    def predict(self, dataloader, device='cpu', return_direction_logits: bool = False,
                return_vol_predictions: bool = False):
        """
        Generate predictions for all samples in the dataloader.

        Parameters
        ----------
        dataloader : torch.utils.data.DataLoader
            DataLoader providing batches of inputs (and optionally targets).
        device : str or torch.device, default 'cpu'
            Device on which to run computations.
        return_direction_logits : bool, default False
            If True, also return the direction-classification head's per-sample logit (§4b). Default
            False preserves the exact old return type/behaviour for every existing call site.
        return_vol_predictions : bool, default False
            If True, also return the volatility-auxiliary head's per-sample prediction (§2). Both
            flags may be on -> a 3-tuple (predictions, logits, vols), same order as ``forward``.

        Returns
        -------
        numpy.ndarray, or tuple
            Array of model predictions for all samples; a direction-logits array is appended iff
            ``return_direction_logits``, then a vol-predictions array iff ``return_vol_predictions``
            (same sample order, same flag ordering as ``forward``).
        """
        self.eval()  # inference mode

        # deactivate shuffling and set batch size to 1:
        temp_loader = DataLoader(dataloader.dataset, batch_size=1, shuffle=False)

        # compute predictions:
        with torch.no_grad():
            for idx, (x, y) in enumerate(tqdm(temp_loader, ncols=200)):
                x = x.to(device)
                if return_direction_logits or return_vol_predictions:
                    result = self(x, return_direction_logits=return_direction_logits,
                                  return_vol_predictions=return_vol_predictions)
                    out, i = result[0], 1
                    if return_direction_logits:
                        logits = result[i].cpu().detach().numpy(); i += 1
                    if return_vol_predictions:
                        vols = result[i].cpu().detach().numpy()
                else:
                    out = self(x)  # run model
                out = out.cpu().detach().numpy()
                if idx == 0:
                    predictions = np.array(out)
                    if return_direction_logits: direction_logits = np.array(logits)
                    if return_vol_predictions: vol_predictions = np.array(vols)
                    continue  # initialise array upon first iteration
                predictions = np.concat((predictions, out))
                if return_direction_logits: direction_logits = np.concatenate((direction_logits, logits))
                if return_vol_predictions: vol_predictions = np.concatenate((vol_predictions, vols))

            result = (predictions,)
            if return_direction_logits: result = result + (direction_logits,)
            if return_vol_predictions: result = result + (vol_predictions,)
            return result if len(result) > 1 else predictions


######################### Predictor classes #########################
class NNPredictor:
    def __init__(self,
                 preset_type: Literal['b1', 'b2', 'c1', 'c2', 'd1', 'd2', 'd3'] = None,
                 name: str = None,
                 # allows for automatic inference of sampling_rate_minutes, daily_prediction_hour,
                 # predict_before_daily_prediction_hour, rolling_window_size and forecast_horizon
                 sampling_rate_minutes: int = 15,  # data import parameters
                 price_csv_path: str = None,
                 price_series: pd.Series = None,
                 price_column: str = 'close',
                 date_column: str = 'date',
                 daily_prediction_hour: int = None,  # data preparation parameters
                 predict_before_daily_prediction_hour: bool = False,
                 rolling_window_size: int = 32,
                 forecast_horizon: int = 12,
                 validation_split: float = 0.2,
                 batch_size: int = 32,

                 forecast_step_loss_weight_range: [float, float] = (1, 0.7),  # eval parameter
                 use_mps_if_available: bool = False,  # device parameter
                 input_representation: Literal['ratio', 'returns'] = 'ratio',  # §6 input transform ablation axis
                 volume_series: pd.Series = None,      # aligned interpolated volume (e.g. data_manager.d_interp_volume)
                 use_volume_feature: bool = False,     # multi-feature axis; requires volume_series when True

                 # training parameters:
                 model_save_directory: str = None,
                 n_train_epochs: int = None,  # if set to some number, trains upon initialisation
                 lr_scheduler: Literal['step', 'plateau'] = 'plateau',
                 initial_lr: float = 0.001,
                 lambda_dir: float = 0.0,     # directional-agreement penalty weight (training objective only)
                 lambda_cls: float = 0.0,     # direction-classification-head BCE weight (training objective only)
                 lambda_vol: float = 0.0,     # volatility-auxiliary-head MSE weight (training objective only; LSTM-only)
                 magnitude_weight: float = 1.0,  # scales the MSE term when lambda_cls>0 (P4 research probe; 1.0=default/byte-identical, 0.0="pure classification")
                 class_balanced: bool = True, # inverse-training-prior pos_weight for the BCE term (§4e)
                 weight_decay: float = 0.0,   # Adam L2 weight decay
                 step_scheduler_step_size: int = 40,
                 plateau_scheduler_factor: float = 0.5,
                 early_stopping_patience: int = 30,  # if 0 doesn't utilise early stopping
                 evaluate_hit_rate_upon_training=True,  # can save run-time especially for short trainig procedures
                 verbose: bool = False):
        ### provided parameters:
        # data preparation:
        if preset_type is None:
            self._sampling_rate_minutes = sampling_rate_minutes
            self._daily_prediction_hour = daily_prediction_hour
            self._predict_before_daily_prediction_hour = predict_before_daily_prediction_hour
            self._rolling_window_size = rolling_window_size
            self._forecast_horizon = forecast_horizon
            self._preset_type = 'custom'
        else:
            preset_type_dict = {
                # values = sampling_rate_min, daily_prediction_hour, predict_before_daily_prediction_hour, rolling_window_size, forecast_horizon
                # 1 hour sampling:
                'b1': (60, 16, True, 42, 14),
                'b2': (60, 16, True, 70, 14),

                # 1 day sampling (with 14h business day duration)
                'c1': (60 * 14, 16, True, 15, 3),
                'c2': (60 * 14, 16, True, 40, 5),

                # 1 week sampling (with 5d business week duration)
                'd1': (60 * 14 * 5, 16, True, 4 * 4, 2),
                'd2': (60 * 14 * 5, 16, True, 6 * 4, 3),
                'd3': (60 * 14 * 5, 16, True, 48, 6),
            }
            self._sampling_rate_minutes, self._daily_prediction_hour, self._predict_before_daily_prediction_hour, self._rolling_window_size, self._forecast_horizon = preset_type_dict[preset_type.lower()]
            self._preset_type = preset_type

        self.name = name
        self._price_csv_path = price_csv_path
        self._price_series = price_series
        self._date_column = date_column
        self._price_column = price_column
        self._validation_split = validation_split
        self._batch_size = batch_size
        self.verbose = verbose
        self._use_mps_if_available = use_mps_if_available
        self._forecast_step_loss_weight_range = forecast_step_loss_weight_range
        self._input_representation = input_representation
        self._volume_series = volume_series
        self._use_volume_feature = use_volume_feature

        # training:
        self.model_save_directory = model_save_directory
        self._n_train_epochs = n_train_epochs
        self._lr_scheduler = lr_scheduler
        self._initial_lr = initial_lr
        self._lambda_dir = lambda_dir
        self._lambda_cls = lambda_cls
        self._lambda_vol = lambda_vol
        self._magnitude_weight = magnitude_weight
        self._class_balanced = class_balanced
        self._weight_decay = weight_decay
        self._step_scheduler_step_size = step_scheduler_step_size
        self._plateau_scheduler_factor = plateau_scheduler_factor
        self._early_stopping_patience = early_stopping_patience
        self.evaluate_hit_rate_upon_training = evaluate_hit_rate_upon_training

        ### placeholders:
        self._X = self._Y = self._X_dates = self._Y_dates = None
        self._X_reference_prices = None
        self._X_last_ratio = None  # §6: ones(n, 1) companion for HitRateMetric's reference under 'returns'
        self._X_train = self._X_val = self._Y_train = self._Y_val = self._X_dates_train = self._X_dates_val = self._Y_dates_train = self._Y_dates_val = None
        self._X_reference_prices_train = self._X_reference_prices_val = None
        self._X_last_ratio_train = self._X_last_ratio_val = None
        self._dataloader_train = self._dataloader_val = None

        self._device = None

        self._predictions_train = None
        self._predictions_val = None
        self._direction_logits_val = None  # §4: cached alongside predictions_val (same invalidation flag)
        self._vol_predictions_val = None   # §4.1: cached alongside predictions_val (same invalidation flag)

        self._loss_criterion = None
        self._train_loss_criterion = None  # composed (MSE + directional penalty/BCE) criterion; training epochs only
        self._train_prior = None  # §4f: cached training up-share (pi), set when lambda_cls > 0
        self._loss_train = self._loss_val = None
        self._hit_rate_train = self._hit_rate_val = None
        self._best_epoch = None  # epoch of best (restored) validation checkpoint; set by run_training

        ### status messages:
        if price_series is None and price_csv_path is None and verbose: print(
            'No price file provided yet. Define price_csv_path to trigger data import.')
        if daily_prediction_hour is None and preset_type is None and verbose: print(
            'No daily prediction hour defined yet, hence currently predictions are carried out at every time step. Define daily_prediction_hour to change this.')

    # str and print operators:
    def __str__(self):
        return self.describe() if self.name is None else self.name

    def __repr__(self):
        return self.describe() if self.name is None else self.name

    def describe(self):
        """ Should be overwritten through inheriting classes. """
        intro_str = "------------------- NNPredictor Instance -------------------\n\n"
        data_str = f"Data Attributes:\n- sampling rate: {self.sampling_rate_minutes} min (= {self.sampling_rate_minutes / 60} h = {self.sampling_rate_minutes /60 /14} d)\n- rolling window size: {self._rolling_window_size}\n- forecast horizon: {self._forecast_horizon}\n- daily prediction hour: {f'{self._daily_prediction_hour}:00\n- predicting at last observation before prediction hour: {self.predict_before_daily_prediction_hour}' if self.daily_prediction_hour is not None else 'None'}\n- validation split: {self._validation_split}\n- amount of training observations: {len(self.X_train)}\n- amount of validation observations: {len(self.X_val)}\n\n"
        if self.n_train_epochs is not None:
            training_str = f"Training Attributes:\n- final training loss: {self.loss_train}\n- final validation loss: {self.loss_val}\n- final training hit-rate: {self.hit_rate_train}\n- final validation hit-rate: {self.hit_rate_val}"
        else:
            training_str = "Model wasn't trained yet (or was imported)."
        return intro_str + data_str + training_str

    ### data import properties:
    @property
    def sampling_rate_minutes(self):
        return self._sampling_rate_minutes

    @property
    def price_csv_path(self):
        return self._price_csv_path

    @price_csv_path.setter
    def price_csv_path(self, value):
        self._price_csv_path = value;
        self.import_data()

    @property
    def price_column(self):
        return self._price_column

    @price_column.setter
    def price_column(self, value):
        self._price_column = value
        if self._price_series is not None: self._price_series.name = value

    @property
    def date_column(self):
        return self._date_column

    @date_column.setter
    def date_column(self, value):
        self._date_column = value
        if self._price_series is not None: self._price_series.index.name = value

    @property
    def price_series(self):
        if self._price_series is None:
            if self.price_csv_path is None:
                raise AttributeError("LSTMPredictor.price_csv_path needs to be provided to import price data.")
            else:
                self.import_data()
        return self._price_series
    @price_series.setter
    def price_series(self, value):
        self._price_series = value
        self._predictions_val = self.predictions_train = None

    ### data preparation properties:
    @property
    def preset_type(self) -> Literal['b1', 'b2', 'c1', 'c2', 'd1', 'd2', 'd3', 'custom']:
        """ Predictor preset_type. """
        return self._preset_type

    @property
    def daily_prediction_hour(self):
        return self._daily_prediction_hour

    @daily_prediction_hour.setter
    def daily_prediction_hour(self, value):
        self._daily_prediction_hour = value
        self.prepare_data()
        self._preset_type = 'custom'

    @property
    def predict_before_daily_prediction_hour(self):
        return self._predict_before_daily_prediction_hour

    @predict_before_daily_prediction_hour.setter
    def predict_before_daily_prediction_hour(self, value):
        self._predict_before_daily_prediction_hour = value
        # re-prepare data if sampling rate is below 1 hour, because point of prediction changes
        if self.sampling_rate_minutes < 60: self.prepare_data()
        self._preset_type = 'custom'

    @property
    def rolling_window_size(self):
        return self._rolling_window_size

    @rolling_window_size.setter
    def rolling_window_size(self, value):
        self._rolling_window_size = value;
        self.prepare_data()
        self._preset_type = 'custom'

    @property
    def forecast_horizon(self):
        return self._forecast_horizon

    @forecast_horizon.setter
    def forecast_horizon(self, value):
        self._forecast_horizon = value;
        self.prepare_data()
        self._preset_type = 'custom'

    @property
    def X(self):
        if self._X is None: self.prepare_data()
        return self._X

    @property
    def Y(self):
        if self._Y is None: self.prepare_data()
        return self._Y

    @property
    def X_dates(self):
        if self._X_dates is None: self.prepare_data()
        return self._X_dates

    @property
    def Y_dates(self):
        if self._Y_dates is None: self.prepare_data()
        return self._Y_dates

    @property
    def X_reference_prices(self):
        """ Per-window reference price (last value of each X window) used to ratio-normalise X/Y. Shape (n_samples, 1). """
        if self._X_reference_prices is None: self.prepare_data()
        return self._X_reference_prices

    @property
    def X_last_ratio(self):
        """
        Always np.ones((n_samples, 1)) by construction (§6): the per-window reference ratio (last
        raw X value divided by itself) is exactly 1.0 regardless of input_representation. Kept
        alongside X because the 'returns' transform changes X's shape/values, and HitRateMetric's
        ``features[:, -1]`` reference must stay meaningful either way -- passing this instead of X
        itself is numerically identical to the old code under 'ratio' (X[:, -1] was already exactly
        1.0 there), so legacy hit-rate values are unaffected bit-for-bit.
        """
        if self._X_last_ratio is None: self.prepare_data()
        return self._X_last_ratio

    @property
    def validation_split(self):
        return self._validation_split

    @validation_split.setter
    def validation_split(self, value):
        self._validation_split = value;
        self.split_data()

    @property
    def X_train(self):
        if self._X_train is None: self.split_data()
        return self._X_train

    @property
    def X_val(self):
        if self._X_val is None: self.split_data()
        return self._X_val

    @property
    def Y_train(self):
        if self._Y_train is None: self.split_data()
        return self._Y_train

    @property
    def Y_val(self):
        if self._Y_val is None: self.split_data()
        return self._Y_val

    @property
    def X_dates_train(self):
        if self._X_dates_train is None: self.split_data()
        return self._X_dates_train

    @property
    def X_dates_val(self):
        if self._X_dates_val is None: self.split_data()
        return self._X_dates_val

    @property
    def Y_dates_train(self):
        if self._Y_dates_train is None: self.split_data()
        return self._Y_dates_train

    @property
    def Y_dates_val(self):
        if self._Y_dates_val is None: self.split_data()
        return self._Y_dates_val

    @property
    def X_reference_prices_train(self):
        if self._X_reference_prices_train is None: self.split_data()
        return self._X_reference_prices_train

    @property
    def X_reference_prices_val(self):
        if self._X_reference_prices_val is None: self.split_data()
        return self._X_reference_prices_val

    @property
    def X_last_ratio_train(self):
        """ Split half of X_last_ratio (§6) -- see that property for what it is and why it exists. """
        if self._X_last_ratio_train is None: self.split_data()
        return self._X_last_ratio_train

    @property
    def X_last_ratio_val(self):
        """ Split half of X_last_ratio (§6) -- see that property for what it is and why it exists. """
        if self._X_last_ratio_val is None: self.split_data()
        return self._X_last_ratio_val

    @property
    def dataset_train(self):
        return TimeSeriesDataset(self.X_train, self.Y_train)

    @property
    def dataset_val(self):
        return TimeSeriesDataset(self.X_val, self.Y_val)

    @property
    def batch_size(self):
        return self._batch_size

    @property
    def dataloader_train(self):
        return DataLoader(self.dataset_train, batch_size=self.batch_size, shuffle=True)

    @property
    def dataloader_val(self):
        # shuffle=False: shuffling val batches never leaked data, but it's pointless and makes val loss
        # traversal order nondeterministic. It also preserves row-wise alignment with Y_val/X_val for
        # nn_model.predict()'s own shuffle=False, batch_size=1 loader used by the hit-rate properties.
        return DataLoader(self.dataset_val, batch_size=self.batch_size, shuffle=False)

    ### training properties: ###
    @property
    def use_mps_if_available(self):
        return self._use_mps_if_available

    @property
    def device(self):
        if self._device is None:
            if torch.cuda.is_available():
                self._device = torch.device(
                    'cuda')  # if ROCm is installed and AMD hardware is supported by such then 'cuda' also refers to AMD GPU acceleration. This however is not possible on mac
                if self.verbose: print("Using GPU:", torch.cuda.get_device_name(torch.cuda.current_device()))
            elif torch.backends.mps.is_available() and self.use_mps_if_available:
                self._device = torch.device('mps')
                if self.verbose: print("Using GPU through Metal Performance Shaders (MPS) backend")
            else:
                self._device = torch.device('cpu')
                if self.verbose: print("Using CPU")
        return self._device

    @property
    def n_train_epochs(self):
        return self._n_train_epochs

    @n_train_epochs.setter
    def n_train_epochs(self, value):
        self._n_train_epochs = value; self.run_training()

    @property
    def lr_scheduler(self):
        return self._lr_scheduler

    @property
    def initial_lr(self):
        return self._initial_lr

    @property
    def lambda_dir(self):
        """
        Directional-agreement hinge penalty weight (training objective only; read-only -- the sweep
        constructs fresh instances, so no setter/criterion-reset bookkeeping is needed).

        DEPRECATED (DIRECTION_SIGNAL_INVESTIGATION.md F5): Stage B's B1 sweep measured this penalty
        inert at every tested lambda_dir -- it is a function of the regression output alone and can
        only relocate which constant is cheapest, never create genuine input-dependence, because
        nothing in the composed objective rewards using the input. Superseded by lambda_cls (§4c),
        which acts on a decoupled classification head via class-balanced BCE (no constant-output
        solution once balanced). Kept for one release of coexistence; do not use for new work.
        """
        return self._lambda_dir

    @property
    def lambda_cls(self):
        """
        Direction-classification-head BCE weight (training objective only; read-only, see lambda_dir).

        0 (default) means no direction head is used and training/prediction are byte-identical to
        pre-§4 behaviour. > 0 attaches a second logit output to the LSTM encoder state (§4a/§4b) and
        trains it with class-balanced BCE (DirectionBCEWeightedMSELoss, §4c) alongside the regression
        MSE -- a penalty that, unlike lambda_dir's hinge, is not minimised by any constant logit once
        the classes are balanced.
        """
        return self._lambda_cls

    @property
    def lambda_vol(self):
        """
        Volatility-auxiliary-head MSE weight (training objective only; read-only, see lambda_dir).

        0 (default) means no vol head is used and training/prediction are byte-identical to pre-P3
        behaviour. > 0 attaches an auxiliary vol-prediction head to the same pre-recursive-feedback
        encoder state the direction head reads (VOLATILITY_AUXILIARY_HEAD_AGENDA.md) and trains it
        with plain MSE on the realized log-std vol target (VolatilityAuxWeightedMSELoss) alongside the
        regression MSE -- giving the shared encoder a reliably learnable input-dependent gradient.
        Requires forecast_horizon >= 2 (enforced in train_loss_criterion). LSTM-only at the model
        level; on TransformerPredictor it is signature-threaded but raises (§4.3).
        """
        return self._lambda_vol

    @property
    def magnitude_weight(self):
        """
        Scale on the regression MSE term when lambda_cls > 0 (read-only; P4 research probe,
        ARCHITECTURE_IMPROVEMENT_PROPOSAL.md §5). 1.0 (default) is byte-identical to pre-P4
        behaviour. 0.0 removes the magnitude MSE from the training objective entirely (the "pure
        classification" arm -- an explicit test of whether F5's mean-attractor, not just an
        outweighed one, is what starves the shared encoder). A model trained at 0.0 has an untrained
        regression head; direction_scores_val already reads from the classifier logit whenever
        lambda_cls > 0, so Dir AUC stays meaningful, but loss_val/hit_rate_val (which consume
        predictions_val) do not -- do not use this outside the P4 research probe.
        """
        return self._magnitude_weight

    @property
    def class_balanced(self):
        """ Whether the BCE term (lambda_cls > 0) uses an inverse-training-prior pos_weight (True,
        default) or 1.0 (False). See train_loss_criterion / §4e. Read-only, see lambda_dir. """
        return self._class_balanced

    @property
    def input_representation(self) -> Literal['ratio', 'returns']:
        """
        Input transform applied to X in prepare_data (§6), read-only (changing it requires a fresh
        instance, like preset_type).

        'ratio' (default): legacy per-window ratio normalisation, X[:, -1] == 1.0 exactly.
        'returns': zero-centred np.diff(X, axis=1) * 100 (window length becomes rolling_window_size -
        1); removes the tiny-informative-variance-atop-large-DC-offset burden identified in F5 as an
        amplifier of the bias-only attractor. Y always stays ratio-space regardless (targets, loss,
        hit-rate, and the RL env's observation contract are unaffected -- this is an input-only
        transform).
        """
        return self._input_representation

    @property
    def use_volume_feature(self) -> bool:
        """ Whether trading volume is windowed as a second input channel (§5.1), read-only. """
        return self._use_volume_feature

    @property
    def n_input_features(self) -> int:
        """ Number of input channels fed to the model: 2 with the volume channel, else 1. """
        return 2 if self._use_volume_feature else 1

    @property
    def train_prior(self):
        """
        Training-split up-share (pi = P(Y_train[:, -1] > 1)), cached by train_loss_criterion the first
        time it is built with lambda_cls > 0. None if lambda_cls == 0 (no head, nothing to calibrate)
        or before the training criterion has ever been constructed. Used for the §4f post-hoc prior
        recalibration (p_true = sigmoid(z + log(pi / (1 - pi)))).
        """
        if self._train_prior is None and self.lambda_cls > 0:
            _ = self.train_loss_criterion  # side effect: caches self._train_prior
        return self._train_prior

    @property
    def pos_weight_used(self):
        """ BCE pos_weight actually used by train_loss_criterion when lambda_cls > 0 (None otherwise;
        harness column §4f). """
        if self.lambda_cls > 0:
            _ = self.train_loss_criterion  # ensure built/cached
            return self._train_loss_criterion.pos_weight
        return None

    @property
    def weight_decay(self):
        """ Adam L2 weight decay (read-only, see lambda_dir). """
        return self._weight_decay

    @property
    def best_epoch(self):
        """ Epoch index of the best (restored) validation checkpoint from the last run_training. """
        return self._best_epoch

    @property
    def step_scheduler_step_size(self):
        return self._step_scheduler_step_size

    @property
    def plateau_scheduler_factor(self):
        return self._plateau_scheduler_factor

    @property
    def early_stopping_patience(self):
        return self._early_stopping_patience

    ### prediction properties: ###
    @property
    def predictions_train(self):
        if self._predictions_train is None:
            self._predictions_train = self.nn_model.predict(self.dataloader_train, device=self.device)
        return self._predictions_train

    @property
    def predictions_val(self):
        if self._predictions_val is None:
            # single invalidation flag (self._predictions_val is None) drives every recomputation, so
            # the logit/vol caches can never go stale relative to predictions_val (every reset site --
            # setters, prepare_data, split_data, run_training's per-epoch reset -- already clears
            # self._predictions_val; no separate reset bookkeeping needed). Request exactly the heads
            # the active config uses (each is only built into the model when its lambda > 0, §4.2):
            want_logits = self.lambda_cls > 0
            want_vol = self.lambda_vol > 0
            if want_logits or want_vol:
                result = self.nn_model.predict(self.dataloader_val, device=self.device,
                                               return_direction_logits=want_logits,
                                               return_vol_predictions=want_vol)
                self._predictions_val, i = result[0], 1
                if want_logits: self._direction_logits_val = result[i]; i += 1
                if want_vol: self._vol_predictions_val = result[i]
            else:
                self._predictions_val = self.nn_model.predict(self.dataloader_val, device=self.device)
        return self._predictions_val

    ### evaluation properties: ###
    @property
    def forecast_step_loss_weight_range(self):
        return self._forecast_step_loss_weight_range

    @forecast_step_loss_weight_range.setter
    def forecast_step_loss_weight_range(self, value):
        """ Changing value re-initialises loss criterion. """
        self._forecast_step_loss_weight_range = value;
        self._loss_criterion = None
        self._train_loss_criterion = None  # otherwise the composed training criterion keeps stale
        # step weights (fine_tune_predictors mutates this range via custom_step_loss_weight_range).

    @property
    def loss_criterion(self):
        """ Forecast step loss weighted according to forecast_step_loss_weight_range. """
        if self._loss_criterion is None: self._loss_criterion = metrics.WeightedMSELoss(
            step_weights=np.linspace(self.forecast_step_loss_weight_range[0],
                                     self.forecast_step_loss_weight_range[1],
                                     self.forecast_horizon))
        return self._loss_criterion

    @property
    def train_loss_criterion(self):
        """
        Criterion used ONLY for training epochs (when lambda_dir > 0), or for BOTH training and
        validation epochs (when lambda_cls > 0 -- see the asymmetry note in run_training). The
        directional hinge penalty (lambda_dir) is trivially zero for the naive prediction and must
        never contaminate anything compared against it (PHASE2 agenda 3f); the classification BCE
        (lambda_cls, §4d) has no such degeneracy (a naive/constant logit scores ln 2, not 0), which is
        exactly why it is allowed onto the validation/checkpoint-selection path. loss_val/loss_train
        recomputation and the naive-baseline diagnostics always stay on the plain loss_criterion
        regardless of lambda_cls/lambda_dir, so cross-config CSV columns stay comparable (§4d).
        Phase 2's recency weighting will extend this same property.
        """
        if self.lambda_vol > 0:
            # VolatilityAuxWeightedMSELoss subclasses DirectionBCEWeightedMSELoss, so it also carries
            # the lambda_cls/pos_weight machinery -- built here so a future lambda_cls x lambda_vol
            # cell composes without a second criterion class (§3a):
            if self._train_loss_criterion is None:
                if self.forecast_horizon < 2:
                    raise ValueError("lambda_vol > 0 requires forecast_horizon >= 2 (a 1-step horizon has "
                                     "identically-zero realized vol -- the target degenerates to log(eps)).")
                pos_weight = 1.0
                if self.lambda_cls > 0:                                   # unchanged §4d/§4e machinery
                    pi = float(np.mean(self.Y_train[:, -1] > 1.0))
                    self._train_prior = pi
                    pos_weight = (1.0 - pi) / pi if self.class_balanced else 1.0
                self._train_loss_criterion = metrics.VolatilityAuxWeightedMSELoss(
                    step_weights=np.linspace(self.forecast_step_loss_weight_range[0],
                                             self.forecast_step_loss_weight_range[1],
                                             self.forecast_horizon),
                    lambda_cls=self.lambda_cls, pos_weight=pos_weight, lambda_vol=self.lambda_vol,
                    magnitude_weight=self.magnitude_weight)
            return self._train_loss_criterion
        if self.lambda_cls > 0:
            if self._train_loss_criterion is None:
                pi = float(np.mean(self.Y_train[:, -1] > 1.0))
                self._train_prior = pi  # §4f: cached for post-hoc prior recalibration
                pos_weight = (1.0 - pi) / pi if self.class_balanced else 1.0
                self._train_loss_criterion = metrics.DirectionBCEWeightedMSELoss(
                    step_weights=np.linspace(self.forecast_step_loss_weight_range[0],
                                             self.forecast_step_loss_weight_range[1],
                                             self.forecast_horizon),
                    lambda_cls=self.lambda_cls, pos_weight=pos_weight,
                    magnitude_weight=self.magnitude_weight)
            return self._train_loss_criterion
        if self.lambda_dir == 0:
            return self.loss_criterion       # identical object -> identical training behaviour
        if self._train_loss_criterion is None:
            self._train_loss_criterion = metrics.DirectionalWeightedMSELoss(
                step_weights=np.linspace(self.forecast_step_loss_weight_range[0],
                                         self.forecast_step_loss_weight_range[1],
                                         self.forecast_horizon),
                lambda_dir=self.lambda_dir)
        return self._train_loss_criterion

    @property
    def loss_train(self):
        """ Final training loss value """
        return self.loss_criterion(self.predictions_train, self.Y_train)

    @property
    def loss_val(self):
        """ Final validation loss value """
        return self.loss_criterion(self.predictions_val, self.Y_val)

    @property
    def hit_rate_train(self):
        """ How often model predicts right direction of price development (hit rate) in training samples. """
        return metrics.HitRateMetric()(self.predictions_train, self.Y_train, self.X_last_ratio_train).item()

    @property
    def hit_rate_val(self):
        """ How often model predicts right direction of price development (hit rate) in validation samples. """
        return metrics.HitRateMetric()(self.predictions_val, self.Y_val, self.X_last_ratio_val)

    @property
    def naive_loss_val(self):
        """
        Loss of trivially predicting 'no change' (ratio 1.0) on the validation split.

        The meaningful comparison is naive_loss_val vs. loss_val: a trained model whose validation
        loss is not clearly below the naive baseline has learned nothing.
        """
        return self.loss_criterion(np.ones_like(self.Y_val), self.Y_val)

    @property
    def naive_hit_rate_val(self):
        """
        Hit-rate of trivially predicting 'no change' (ratio 1.0) on the validation split.

        Caveat: sign(1.0 - 1.0) == 0 for the naive prediction, so this counts a hit only when the
        target is *exactly* flat -- expect it to be close to 0. That is itself informative; use
        naive_loss_val (not this) as the primary naive-baseline comparison.
        """
        return metrics.HitRateMetric()(np.ones_like(self.Y_val), self.Y_val, self.X_last_ratio_val)

    @property
    def direction_scores_val(self):
        """
        Direction score per val sample (higher = more "up"), consumed by evaluation.py's
        base-rate-insensitive metrics (DIRECTION_SIGNAL_INVESTIGATION.md §3).

        If a direction-classification head exists (lambda_cls > 0, §4), returns the raw classifier
        logit -- recalibration (§4f) is a fixed logit shift and does not change AUC ranking, so the
        raw logit is the correct AUC input. Otherwise falls back to the regression's predicted
        final-step move (predictions_val[:, -1] - 1.0), the pre-§4 behaviour.
        """
        if self.lambda_cls > 0:
            _ = self.predictions_val  # ensure _direction_logits_val is populated/fresh
            return self._direction_logits_val
        predictions_val = np.atleast_2d(self.predictions_val)
        return predictions_val[:, -1] - 1.0

    @property
    def dir_auc_val(self):
        """ Base-rate-insensitive direction AUC on the validation split (evaluation.direction_auc). """
        return evaluation.direction_auc(self.direction_scores_val, self.Y_val[:, -1] > 1.0)

    @property
    def balanced_accuracy_val(self):
        """ Balanced accuracy (0.5 for any constant predictor, regardless of base rate) on the
        validation split (evaluation.balanced_accuracy). """
        return evaluation.balanced_accuracy(self.direction_scores_val > self._direction_threshold(),
                                            self.Y_val[:, -1] > 1.0)

    @property
    def prediction_std_ratio_val(self):
        """
        Collapse tripwire (F1): ratio of predicted final-step move std to target final-step move std
        on the validation split. < 0.1 means the model is (near-)constant-output regardless of input
        -- Stage A/B1's models all measured 0.000-0.004 here despite ValHR of 53-69%.
        """
        predictions_val = np.atleast_2d(self.predictions_val)
        target_std = float(np.std(self.Y_val[:, -1]))
        if target_std == 0:
            return np.nan
        return float(np.std(predictions_val[:, -1]) / target_std)

    @property
    def vol_corr_val(self):
        """
        Pearson r between the vol head's validation predictions and the realized log-std vol target
        (§4.4) -- the mechanism read-out: "did the vol head actually learn vol?".

        np.nan when lambda_vol == 0 (no vol head). Otherwise correlates _vol_predictions_val
        (populated via predictions_val) against evaluation.realized_vol_target(self.Y_val), returning
        np.nan if either side is constant (zero std -> undefined correlation). Separates the two null
        stories the §6 experiment must distinguish: "vol learned, direction unmoved" (F3-ceiling
        evidence) vs "vol not learned" (a plumbing/lambda-scale failure).
        """
        if self.lambda_vol == 0:
            return np.nan
        _ = self.predictions_val  # ensure _vol_predictions_val is populated/fresh
        preds = np.asarray(self._vol_predictions_val, dtype=float).ravel()
        target = evaluation.realized_vol_target(self.Y_val)
        if np.std(preds) == 0 or np.std(target) == 0:
            return np.nan
        return float(np.corrcoef(preds, target)[0, 1])

    def _direction_threshold(self) -> float:
        """
        Decision threshold for direction_scores_val: 0.0 for regression scores (predicted move
        p - 1, unaffected by lambda_cls == 0), or the recalibrated 0.5-equivalent raw-logit threshold
        for a §4 classifier head (the p_true == 0.5 boundary sits at raw logit
        z == -log(pi / (1 - pi)), the inverse of the §4f recalibration shift).
        """
        if self.lambda_cls > 0 and self.train_prior is not None:
            pi = self.train_prior
            return float(-np.log(pi / (1.0 - pi)))
        return 0.0

    ### data preparation methods: ###
    def import_data(self):
        """ Import data from LSTMPredictor.price_csv_path file (if _price_series is None). """
        if self._price_series is None:
            self._price_series = preprocessing.read_price_csv(csv_path=self._price_csv_path,
                                                              date_column=self._date_column,
                                                              price_column=self._price_column)
        self._predictions_val = self._predictions_train = None

    def prepare_data(self):
        """
        Leverages preprocessing.create_rolling_window_view().

        Creates a rolling window matrix of training data and target values based on a time-series with datetime index.
        Columns of training data are defined by rolling_window_size, columns of target data by forecast_horizon.

        For intra-day predictions, the method allows for defining the ending point of each rolling window (and
        hence starting point of target values) with daily_prediction_hour. E.g. daily_prediction_hour=15 will lead
        to the targets always starting at the first sample after 3 pm.
        This further requires specifying sampling_rate_minutes to find the first entry in that prediction hour.
        """
        if self.use_volume_feature:
            # multi-feature path (§5.1): price is channel 0, z-scored log-volume is channel 1. The
            # price channel goes through the exact same ratio (+ optional returns) pipeline as the
            # single-feature else-branch, so its values are bit-identical to a no-volume model.
            if self._volume_series is None:
                raise ValueError("use_volume_feature=True requires volume_series.")
            X_p, X_v, self._Y, self._X_dates, self._Y_dates = preprocessing.create_rolling_window_views_aligned(
                primary_series=self.price_series, secondary_series=self._volume_series,
                rolling_window_size=self.rolling_window_size, forecast_horizon=self.forecast_horizon,
                sampling_rate_minutes=self.sampling_rate_minutes, daily_prediction_hour=self.daily_prediction_hour,
                predict_before_daily_prediction_hour=self.predict_before_daily_prediction_hour, verbose=self.verbose)
            X_p, self._Y, self._X_reference_prices = preprocessing.normalise_windows(X_p, self._Y)
            self._X_last_ratio = np.ones((len(X_p), 1), dtype=X_p.dtype)
            Z_v = preprocessing.normalise_volume_windows(X_v)
            if self.input_representation == 'returns':
                X_p = np.diff(X_p, axis=1) * 100.0
                Z_v = Z_v[:, 1:]                                     # §4.4 column alignment
            self._X = np.stack([X_p, Z_v], axis=-1)                 # (n, RW or RW-1, 2); channel 0 = price
        else:
            (self._X, self._Y, self._X_dates, self._Y_dates
             ) = preprocessing.create_rolling_window_view(input_series=self.price_series,
                                                          rolling_window_size=self.rolling_window_size,
                                                          forecast_horizon=self.forecast_horizon,
                                                          sampling_rate_minutes=self.sampling_rate_minutes,
                                                          daily_prediction_hour=self.daily_prediction_hour,
                                                          predict_before_daily_prediction_hour=self.predict_before_daily_prediction_hour,
                                                          verbose=self.verbose)
            # per-window ratio normalisation: divide each (X, Y) row-pair by its own last X value
            # (X[:, -1] == 1.0 exactly afterwards) instead of a globally-fit z-score. Stateless -> no
            # leakage risk across the train/val split; reference prices are kept to de-normalise later.
            self._X, self._Y, self._X_reference_prices = preprocessing.normalise_windows(self._X, self._Y)

            # reference-ratio companion array (§6): always exactly 1.0 by construction (X[:, -1] / itself)
            # regardless of input_representation -- computed BEFORE the optional 'returns' transform below
            # so it stays meaningful once that transform changes X's shape/values:
            self._X_last_ratio = np.ones((len(self._X), 1), dtype=self._X.dtype)

            if self.input_representation == 'returns':
                # zero-centred, O(1)-scaled step representation (§6, F5): the informative variance reaching
                # linear_1 rises from ~1e-4 of a ~1.0 DC offset to ~unit scale, removing the amplification
                # burden F5 identified as favouring the bias-only attractor. Window length becomes RW - 1;
                # Y stays ratio-space (targets/loss/hit-rate/env contract all unchanged -- input-only transform).
                self._X = np.diff(self._X, axis=1) * 100.0

        self._predictions_train = self._predictions_val = None  # and reset predictions

    def split_data(self, verbose: bool = None):
        """
        Leverages preprocessing.create_train_validation_split.

        Splits training and target values into a fixed chronological training and validation split.
        A gap of `rolling_window_size + forecast_horizon` rows is discarded between the two splits to
        prevent overlapping-window leakage: this is a conservative (row-based, not sample-based) bound
        that is always sufficient regardless of daily_prediction_hour row spacing, and exact for
        c/d-presets (whose consecutive rows are already 1 sample apart).
        """
        (self._X_train, self._X_val, self._Y_train, self._Y_val,
         self._X_dates_train, self._X_dates_val, self._Y_dates_train, self._Y_dates_val,
         self._X_reference_prices_train, self._X_reference_prices_val,
         self._X_last_ratio_train, self._X_last_ratio_val,
         ) = preprocessing.create_train_validation_split(X=self.X,
                                                         Y=self.Y,
                                                         X_dates=self.X_dates,
                                                         Y_dates=self.Y_dates,
                                                         verbose=self.verbose if verbose is None else verbose,
                                                         validation_split=self.validation_split,
                                                         gap_size=self.rolling_window_size + self.forecast_horizon,
                                                         extra_arrays=(self.X_reference_prices, self.X_last_ratio))
        self._predictions_train = self._predictions_val = None  # and reset predictions

    ### plotting methods:
    def plot_train_validation_overview(self):
        """ Plot training and validation data highlighted by colors. """
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(self.Y_dates_train[:, 0], self.Y_train[:, 0] * self.X_reference_prices_train[:, 0], label='Training Data',
                color='blue')  # use first column (first price in forecast sequence)
        ax.plot(self.Y_dates_val[:, 0], self.Y_val[:, 0] * self.X_reference_prices_val[:, 0], label='Validation Data',
                color='red')
        ax.set_xlabel('Date')
        ax.set_ylabel('Price')
        ax.set_title('Data Overview')
        ax.grid(True)
        ax.legend()

    def plot_prediction_overview(self, data_split: Literal['training', 'validation'] = 'validation',
                                 day_slice: (int, int) = None, custom_plot_title: str = None,
                                 X_color: str = 'blue', Y_color: str = 'red', pred_color: str = 'green',
                                 plot_size: (int, int) = (12, 6),
                                 ) -> None:
        """ Plot prediction overview on training or validation data. """
        predictions_per_day = 1

        # select training or validation data:
        predictions = self.predictions_train if data_split == 'training' else self.predictions_val
        X_dates = self.X_dates_train if data_split == 'training' else self.X_dates_val
        X = self.X_train if data_split == 'training' else self.X_val
        Y_dates = self.Y_dates_train if data_split == 'training' else self.Y_dates_val
        Y = self.Y_train if data_split == 'training' else self.Y_val
        reference_prices = self.X_reference_prices_train if data_split == 'training' else self.X_reference_prices_val

        # prepare day_slice:
        if day_slice is None or len(day_slice) != 2:
            day_slice = (0, len(predictions))

        # plot result for daily multi-step predictions:
        marker = None if self.forecast_horizon > 1 else 'o'  # need to specify marker if single predictions are plotted
        fig, ax = plt.subplots(figsize=plot_size)
        for ind, (x_datetime, features, y_datetime, pred, target, ref) in enumerate(
                zip(X_dates, X, Y_dates, predictions, Y, reference_prices)):
            # plot only days within day_slice:
            if ind / predictions_per_day < day_slice[0]: continue
            if ind / predictions_per_day >= day_slice[1]: break  # plot only that many days

            # plot features (ratio-space values * reference price -> back to price space):
            if features.ndim == 2: features = features[:, 0]  # multi-feature X: plot the price channel only (§5.1)
            ax.plot(x_datetime, features * ref, color=X_color)
            # plot prediction and target:
            ax.plot(y_datetime, target * ref, color=Y_color, linewidth=3, marker=marker)
            ax.plot(y_datetime, pred * ref, color=pred_color, linestyle='--', marker=marker)

        ax.set_xlabel('Date')
        ax.set_ylabel('Price')
        ax.set_title('Result Overview' if custom_plot_title is None else custom_plot_title)
        legend_elements = [Line2D([0], [0], color=X_color, label='Training Prices'),
                           Line2D([0], [0], color=Y_color, label='Target Prices', linewidth=3,
                                  marker=marker),
                           Line2D([0], [0], color=pred_color, label='Predicted Prices', linestyle='--',
                                  marker=marker), ]
        ax.legend(handles=legend_elements)
        ax.grid(True)
        plt.show()

    ### training and prediction methods:
    @property
    def nn_model(self):
        """ Needs to be overwritten with reference to actual model (e.g. lstm_model, transformer_model, ...). """
        raise NotImplementedError("This property needs to be overwritten in subclasses with reference to actual model (e.g. lstm_model, transformer_model, ...).")

    def save_model_file(self):
        """ Needs to be overwritten with specific model mechanics. """
        raise NotImplementedError("This method needs to be overwritten in subclasses with specific model mechanics.")

    def run_training(self, custom_n_epochs: int = None, custom_early_stopping_patience: int = None,
                     visualise_validation_predictions_every: int = None, **run_epoch_kwargs):
        """ Train transformer model. """
        if custom_n_epochs is not None: self._n_train_epochs = custom_n_epochs  # don't set property here but attribute because otherwise run_training is re-triggered
        if custom_early_stopping_patience is not None: self._early_stopping_patience = custom_early_stopping_patience

        # initialise optimiser and scheduler:
        optimiser = optim.Adam(self.nn_model.parameters(), lr=self.initial_lr, betas=(0.9, 0.98),
                               eps=1e-9, weight_decay=self.weight_decay)  # beta and eps are standard values
        # derived from github. Adam's coupled L2 decay is fine at the 1e-5..1e-3 magnitudes Stage B sweeps;
        # switching to decoupled AdamW would be a one-word swap, deliberately out of scope for now.
        if self.lr_scheduler == 'step':
            scheduler = optim.lr_scheduler.StepLR(optimiser, self.step_scheduler_step_size, gamma=0.1)
        elif self.lr_scheduler == 'plateau':
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimiser, factor=self.plateau_scheduler_factor,
                                                             patience=5)
        else:
            raise ValueError("scheduler_to_use has to be either 'step' or 'plateau'!")

        # training loop:
        progress_bar = tqdm(range(self.n_train_epochs),
                            desc=f'Train loss: - | Val Loss: - | Patience {'/' if self.early_stopping_patience == 0 else f'{0}/{self.early_stopping_patience}'} | LRate: - | Progress',
                            ncols=200)
        loss_train_history, loss_val_history = [], []

        # best-checkpoint tracking: initialised before the loop, independent of early stopping being
        # enabled, so that training always ends on the best validation epoch, not just the last one.
        # This is only meaningful because the validation split is now fixed (Phase 1.2) rather than
        # re-randomised every few epochs -- "best loss so far" would be meaningless across different
        # validation sets.
        best_loss_val = float('inf')
        best_loss_train = None
        best_epoch = -1
        best_state_dict = None
        counter = 0

        for epoch in progress_bar:
            # eventually visualise training progress:
            if visualise_validation_predictions_every is not None:
                if epoch % visualise_validation_predictions_every == 0:
                    print("Plotting validation split prediction overview.")
                    self.plot_prediction_overview(custom_plot_title=f"Validation Split Predictions Epoch {epoch}")

            # conduct training step:
            # ASYMMETRY (load-bearing, differs between lambda_dir and lambda_cls -- see §4d):
            # - lambda_dir > 0: training epoch uses train_loss_criterion (MSE + directional hinge),
            #   validation stays on the plain loss_criterion. The hinge is trivially zero for the naive
            #   ('no change') prediction, so it must never contaminate anything compared against that
            #   baseline (agenda 1d.4) -- best-checkpoint/early-stopping select on plain-MSE loss_val.
            # - lambda_cls > 0: BOTH epochs use train_loss_criterion (MSE + class-balanced BCE), so
            #   best-checkpoint/early-stopping select for direction skill, not for the flattest
            #   constant. This does not repeat the lambda_dir mistake: the BCE has no such degeneracy
            #   (a naive/constant logit scores ln 2, not 0), and the *recorded* loss_val/loss_train
            #   PROPERTIES (used by the naive-baseline diagnostics and the harness columns) always
            #   recompute via the plain loss_criterion regardless of lambda_cls, so cross-config
            #   comparability is preserved automatically (same mechanism as agenda 1d.5).
            # - lambda_vol > 0: same as lambda_cls -- the vol MSE has no naive-prediction degeneracy
            #   either (a constant vol prediction scores the target's full variance; the best constant
            #   is its mean, still > 0), so it is allowed onto the validation/checkpoint path, and the
            #   recorded loss_val/loss_train still recompute on the plain loss_criterion.
            val_criterion = (self.train_loss_criterion if (self.lambda_cls > 0 or self.lambda_vol > 0)
                             else self.loss_criterion)
            loss_train, lr_train = self.nn_model.run_epoch(self.dataloader_train, optimiser=optimiser,
                                                             device=self.device, loss_criterion=self.train_loss_criterion,
                                                             is_training=True, **run_epoch_kwargs)
            loss_val, _ = self.nn_model.run_epoch(self.dataloader_val, optimiser=optimiser, device=self.device,
                                                    loss_criterion=val_criterion, is_training=False, **run_epoch_kwargs)

            # every training epoch needs to reset recent predictions:
            self._predictions_val = self._predictions_train = None

            # scheduler step (ReduceLROnPlateau.step(loss_val) does not modify the model, so it's safe
            # to call before the checkpoint comparison below):
            if self.lr_scheduler == 'plateau':
                scheduler.step(loss_val)
            else:
                scheduler.step()

            loss_train_history.append(loss_train);
            loss_val_history.append(loss_val)

            # best-checkpoint tracking + early stopping check:
            if loss_val < best_loss_val:
                best_loss_val = loss_val
                best_loss_train = loss_train
                best_epoch = epoch
                best_state_dict = copy.deepcopy(self.nn_model.state_dict())  # deepcopy is mandatory:
                # state_dict() returns references to live parameter tensors, so without deepcopy the
                # "checkpoint" would mutate with every subsequent optimiser.step() and silently keep
                # the last-epoch weights -- exactly the bug this checkpoint mechanism exists to fix.
                counter = 0
            else:
                counter += 1
                if self.early_stopping_patience != 0 and counter >= self.early_stopping_patience:
                    print(f"Early stopping at epoch {epoch}; restoring best epoch {best_epoch} (val loss {best_loss_val})")
                    self._n_train_epochs = epoch + 1
                    break

            # progress bar for visualisation:
            progress_bar.desc = f'Train loss: {loss_train} | Val Loss: {loss_val}  | Patience {'/' if self.early_stopping_patience == 0 else f'{counter}/{self.early_stopping_patience}'} | LRate: {lr_train} | Progress'

        # restore best-epoch weights (runs on both break and normal loop completion) and report the
        # best (not last) losses -- training to a fixed epoch count should still end on the best epoch:
        if best_state_dict is not None:
            self.nn_model.load_state_dict(best_state_dict)
            self._predictions_train = self._predictions_val = None  # force recompute with restored weights,
            # BEFORE hit_rate_train/hit_rate_val are evaluated below, so the saved filename's ValHR
            # (which PredictorManager uses to *select* models) describes the restored, not discarded, weights.
        loss_train, loss_val = best_loss_train, best_loss_val

        # save final (best) losses and the best epoch (recorded by the Stage B sweep harness;
        # convergence speed vs window size is itself a finding -- cf. Stage A's d3 best-epoch-4 collapse):
        self._loss_train = loss_train
        self._loss_val = loss_val
        self._best_epoch = best_epoch

        # save model:
        # NOTE: when lambda_dir > 0 the loss_train local (returned by the training run_epoch) includes
        # the directional penalty, so the filename's TrainL{...} describes the *composed* objective while
        # ValL{...} is plain MSE. This is intentional -- do NOT "fix" ValL/TrainL to match. The
        # selection-relevant field PredictorManager reads is ValHR, and Stage B never saves sweep models.
        # (The recomputed loss_train/loss_val properties are clean: they call the plain loss_criterion.)
        if self.model_save_directory is not None:
            self.save_model_file(
                custom_title_identifier=f"TrainL{loss_train} ValL{loss_val} TrainHR{self.hit_rate_train} ValHR{self.hit_rate_val}" if self.evaluate_hit_rate_upon_training else f"TrainL{loss_train} ValL{loss_val}")

        # loss progression plot and training info:
        if self.verbose:
            print(
                f"Training finished.\nFinal loss training data: {loss_train}\t\t\t\tValidation data: {loss_val}", f"\nFinal hit-rate training data: {self.hit_rate_train}\t\t\tValidation data: {self.hit_rate_val}" if self.evaluate_hit_rate_upon_training else "")
            print(f"Naive ('no change') baseline -- validation loss: {self.naive_loss_val}\t\tvalidation hit-rate: {self.naive_hit_rate_val}\n(model val loss should be clearly below the naive baseline; otherwise the model has learned nothing.)")
            fig, ax = plt.subplots(figsize=(12, 6))
            ax.plot(range(len(loss_train_history)), loss_train_history, label='Training loss', color='blue')
            ax.plot(range(len(loss_val_history)), loss_val_history, label='Validation loss', color='red')
            ax.set_xlabel('Epochs')
            ax.set_ylabel('Loss')
            ax.grid(True)
            ax.legend()
            ax.set_title('Training Progress')

    def predict(self, input_values: Union[pd.Series, np.array],
                input_dates: np.array = None,
                dtype: Literal['pandas', 'numpy'] = 'numpy',
                return_tendency: bool = False,
                volume_input: Union[pd.Series, np.array] = None,):
        """ Predict prices on new values. """
        if self.use_volume_feature and volume_input is None:
            raise ValueError(f"Predictor '{self.name}' has use_volume_feature=True: predict() requires "
                             f"volume_input (RLTradingEnv.get_predictor_volume_input supplies this).")
        try:
            input_dates = np.array(input_values.index, dtype=np.datetime64) if input_dates is None else input_dates
            dates_provided = True
        except AttributeError:
            dates_provided = False
        input_values = np.array(input_values, dtype=np.float32)

        # normalise input using per-window ratio normalisation: divide by the last (most recent) price,
        # so the model sees the same ~1.0-centred ratio space it was trained on. reference_price is
        # whatever series the caller feeds in (ETF-scaled or index-scaled) -- no separate
        # non_etf_price_factor-style conversion is needed here, only for display purposes.
        reference_price = float(input_values[-1])
        if reference_price <= 0:
            raise ValueError(f"Last input value (used as normalisation reference) must be positive, got {reference_price}.")
        normalised_input = np.array(input_values / reference_price, dtype=np.float64)

        # §6: 'returns' representation feeds the model zero-centred diffs, not the ratio window
        # itself -- window length shrinks by 1 (matches prepare_data's np.diff(X, axis=1) transform).
        # The raw input_values length requirement therefore stays rolling_window_size either way
        # (the caller always supplies the same number of raw prices); only the transformed tensor
        # fed to the model differs in length.
        model_input = normalised_input
        if self.input_representation == 'returns':
            model_input = np.diff(normalised_input) * 100.0

        if self.use_volume_feature:
            # mirrors prepare_data's multi-feature branch exactly (§5.1/§4.4): channel 0 = price (same
            # transform as above), channel 1 = per-window z-scored log-volume, column-aligned by
            # dropping the first entry under 'returns' the same way the price diff shrinks by one.
            volume_values = np.array(volume_input, dtype=np.float64)
            if len(volume_values) != self.rolling_window_size:
                raise ValueError(f"volume_input length needs to match model's rolling window size "
                                 f"({self.rolling_window_size}), got {len(volume_values)}.")
            Z_v = preprocessing.normalise_volume_windows(volume_values.reshape(1, -1))[0]
            if self.input_representation == 'returns':
                Z_v = Z_v[1:]
            stacked_input = np.stack([model_input, Z_v], axis=-1)  # (seq_len, 2), channel 0 = price
            input_tensor = torch.unsqueeze(torch.Tensor(stacked_input), dim=0)  # (1, seq_len, 2)
        else:
            # convert to required shape (batch_size, sequence_length, features)
            input_tensor = torch.unsqueeze(torch.Tensor(model_input), dim=0)
            input_tensor = torch.unsqueeze(input_tensor, dim=2)
        expected_len = self.rolling_window_size - 1 if self.input_representation == 'returns' else self.rolling_window_size
        if input_tensor.size()[1] != expected_len:
            raise ValueError(
                f"Input values length needs to match model's rolling window size ({self.rolling_window_size})"
                + (" minus 1 under the 'returns' input_representation (a diffed window)."
                   if self.input_representation == 'returns' else ""))

        # call model and re-transform input (model outputs are ratio-space; multiply back by
        # reference_price to return to price space).
        # eval() + no_grad() are required here: without eval(), dropout stays active during
        # single-window inference, making predict() nondeterministic run-to-run.
        self.nn_model.eval()
        direction_probability = None
        with torch.no_grad():
            if self.lambda_cls > 0:
                # §4f: recalibrate the raw head logit to the true (unbalanced) posterior via a fixed
                # logit shift -- NOT Platt scaling (deferred; see DirectionBCEWeightedMSELoss/§4f docs).
                raw_predictions, direction_logit = self.nn_model(input_tensor, return_direction_logits=True)
                direction_logit = float(np.squeeze(direction_logit.cpu().detach().numpy()))
                pi = self.train_prior
                shift = float(np.log(pi / (1.0 - pi))) if (pi is not None and 0.0 < pi < 1.0) else 0.0
                direction_probability = float(1.0 / (1.0 + np.exp(-(direction_logit + shift))))
            else:
                raw_predictions = self.nn_model(input_tensor)
        predictions = raw_predictions.cpu().detach().numpy()
        predictions = np.squeeze(predictions) * reference_price
        if dates_provided:
            prediction_dates = pd.date_range(input_dates.max() + pd.Timedelta(f'{self.sampling_rate_minutes}min'),
                                             input_dates.max() + self.forecast_horizon * pd.Timedelta(
                                                 f'{self.sampling_rate_minutes}min'),
                                             freq=f"{self.sampling_rate_minutes}min")
        else:
            prediction_dates = range(len(input_values), len(input_values) + len(predictions))
        # tendency: recalibrated classifier probability when a direction head exists (§4f), else the
        # legacy price-comparison rule. The RL env's observation contract is otherwise unchanged --
        # potentials stay price-space regardless of which rule derives 'tendency'.
        if direction_probability is not None:
            tendency = 'up' if direction_probability > 0.5 else 'down'
        else:
            tendency = 'up' if (predictions[-1] > input_values[-1]) else 'down'

        if self.verbose:
            if dates_provided: input_dates = pd.to_datetime(input_dates)
            fig, ax = plt.subplots(figsize=(12, 6))
            ax.plot(input_dates if dates_provided else range(len(input_values)), input_values, color='blue', label='Input Prices')
            ax.plot(prediction_dates,
                    predictions, color='green', label='Predicted Prices')
            print(f'Prices are expected to go {tendency.upper()}!')
            # formatting:
            ax.set_xlabel('Date' if dates_provided else 'Timestep')
            ax.set_ylabel('Price')
            ax.set_title('Prediction Overview')
            ax.legend()

        # what to return: default (lambda_cls == 0, dtype='numpy') output stays the exact legacy
        # (predictions, prediction_dates) tuple -- direction_probability is only appended when a
        # direction head exists, and only in the tuple-returning branch (the dtype='pandas' branch's
        # existing return_tendency interaction is a pre-existing edge case, left untouched):
        if dtype == 'pandas': output = pd.Series(index=prediction_dates, data=predictions)
        else: output = predictions, prediction_dates
        if self.lambda_cls > 0 and isinstance(output, tuple):
            output = output + (direction_probability,)
        if return_tendency: return output + tuple([tendency])
        else: return output


class LSTMPredictor(NNPredictor):
    """ LSTM based stock price predictor framework. """
    def __init__(self,
                 # base class parameters:
                 preset_type: Literal['b1', 'b2', 'c1', 'c2', 'd1', 'd2', 'd3'] = None,
                 # allows for automatic inference of sampling_rate_minutes, daily_prediction_hour,
                 # predict_before_daily_prediction_hour, rolling_window_size and forecast_horizon
                 name: str = None,
                 sampling_rate_minutes: int = 15,  # data import parameters
                 price_csv_path: str = None,
                 price_series: pd.Series = None,
                 price_column: str = 'close',
                 date_column: str = 'date',
                 daily_prediction_hour: int = None,  # data preparation parameters
                 predict_before_daily_prediction_hour: bool = False,
                 rolling_window_size: int = 32,
                 forecast_horizon: int = 12,
                 validation_split: float = 0.2,
                 batch_size: int = 32,
                 forecast_step_loss_weight_range: [float, float] = (1, 0.7),  # eval parameter
                 use_mps_if_available: bool = False,  # training parameter
                 input_representation: Literal['ratio', 'returns'] = 'ratio',  # §6 input transform ablation axis
                 volume_series: pd.Series = None,      # aligned interpolated volume (multi-feature axis)
                 use_volume_feature: bool = False,

                 # lstm-specific parameters:
                 model_load_file_path: str = None,  # model parameters
                 hidden_lstm_layer_size: int = 64,
                 n_lstm_layers: int = 3,
                 dropout: float = 0.3,
                 use_final_hidden_state: bool = False,
                 use_pre_lstm_fc_layer: bool = True,
                 init_weights: bool = True,

                 model_save_directory: str = None,
                 n_train_epochs: int = None,  # if set to some number, trains upon initialisation
                 lr_scheduler: Literal['step', 'plateau'] = 'plateau',
                 initial_lr: float = 0.001,
                 lambda_dir: float = 0.0,     # directional-agreement penalty weight (training objective only)
                 lambda_cls: float = 0.0,     # direction-classification-head BCE weight (training objective only)
                 lambda_vol: float = 0.0,     # volatility-auxiliary-head MSE weight (training objective only)
                 magnitude_weight: float = 1.0,  # scales the MSE term when lambda_cls>0 (P4 research probe)
                 class_balanced: bool = True, # inverse-training-prior pos_weight for the BCE term (§4e)
                 weight_decay: float = 0.0,   # Adam L2 weight decay
                 step_scheduler_step_size: int = 40,
                 plateau_scheduler_factor: float = 0.5,
                 early_stopping_patience: int = 30,  # if 0 doesn't utilise early stopping
                 verbose=True,  # other parameters
                 evaluate_hit_rate_upon_training=True,  # can save run-time especially for short training procedures
                 ):
        super().__init__(price_csv_path=price_csv_path, price_series=price_series,
                         date_column=date_column,
                         price_column=price_column,
                         preset_type=preset_type, name=name, rolling_window_size=rolling_window_size,
                         forecast_horizon=forecast_horizon, sampling_rate_minutes=sampling_rate_minutes,
                         validation_split=validation_split,
                         daily_prediction_hour=daily_prediction_hour,
                         predict_before_daily_prediction_hour=predict_before_daily_prediction_hour,
                         batch_size=batch_size, forecast_step_loss_weight_range=forecast_step_loss_weight_range,
                         use_mps_if_available=use_mps_if_available,
                         input_representation=input_representation,
                         volume_series=volume_series,
                         use_volume_feature=use_volume_feature,
                         model_save_directory=model_save_directory,
                         n_train_epochs=n_train_epochs,
                         lr_scheduler=lr_scheduler,
                         initial_lr=initial_lr,
                         lambda_dir=lambda_dir,
                         lambda_cls=lambda_cls,
                         lambda_vol=lambda_vol,
                         magnitude_weight=magnitude_weight,
                         class_balanced=class_balanced,
                         weight_decay=weight_decay,
                         step_scheduler_step_size=step_scheduler_step_size,
                         plateau_scheduler_factor=plateau_scheduler_factor,
                         early_stopping_patience=early_stopping_patience,
                         evaluate_hit_rate_upon_training=evaluate_hit_rate_upon_training,
                         verbose=verbose)
        self.verbose = verbose

        ### provided model parameters:
        self._hidden_lstm_layer_size = hidden_lstm_layer_size
        self._n_lstm_layers = n_lstm_layers
        self._dropout = dropout
        self._use_final_hidden_state = use_final_hidden_state
        self._use_pre_lstm_fc_layer = use_pre_lstm_fc_layer
        self._init_weights = init_weights

        # model placeholder and import:
        self._lstm_model = None
        if model_load_file_path is not None: self.load_model_from_pt_file(model_load_file_path)

        # eventually start training:
        if n_train_epochs is None:
            if verbose:
                print(
                    'No training epochs defined upon initialisation. Define LSTMPredictor.n_train_epochs to start training procedure.')
        else:
            self.run_training()
            if verbose:
                print('Training finished. Plotting results for validation split:')
                self.plot_prediction_overview(day_slice=(0, 5))

    # if no name is provided, this method is called as str-representation:
    def describe(self):
        intro_str = "------------------- LSTMPredictor Instance -------------------\n\n"
        data_str = f"Data Attributes:\n- sampling rate: {self.sampling_rate_minutes} min (= {self.sampling_rate_minutes / 60} h = {self.sampling_rate_minutes /60 /14} d)\n- rolling window size: {self._rolling_window_size}\n- forecast horizon: {self._forecast_horizon}\n- daily prediction hour: {f'{self._daily_prediction_hour}:00\n- predicting at last observation before prediction hour: {self.predict_before_daily_prediction_hour}' if self.daily_prediction_hour is not None else 'None'}\n- validation split: {self._validation_split}\n- amount of training observations: {len(self.X_train)}\n- amount of validation observations: {len(self.X_val)}\n\n"
        model_str = f"Model Attributes:\n- hidden LSTM layers: {self.hidden_lstm_layer_size}\n- number of LSTM layers: {self.n_lstm_layers}\n- pre LSTM fully connected layer: {self.use_pre_lstm_fc_layer}\n\n"
        if self.n_train_epochs is not None:
            training_str = f"Training Attributes:\n- final training loss: {self.loss_train}\n- final validation loss: {self.loss_val}\n- final training hit-rate: {self.hit_rate_train}\n- final validation hit-rate: {self.hit_rate_val}"
        else:
            training_str = "Model wasn't trained yet (or was imported)."
        return intro_str + data_str + model_str + training_str

    # model parameters:
    @property
    def hidden_lstm_layer_size(self):
        return self._hidden_lstm_layer_size

    @hidden_lstm_layer_size.setter
    def hidden_lstm_layer_size(self, value):
        """ Changing value re-initialises LSTM model. """
        self._hidden_lstm_layer_size = value
        self._lstm_model = None
        self._predictions_val = self._predictions_train = None

    @property
    def n_lstm_layers(self):
        return self._n_lstm_layers

    @n_lstm_layers.setter
    def n_lstm_layers(self, value):
        """ Changing value re-initialises LSTM model. """
        self._n_lstm_layers = value
        self._lstm_model = None
        self._predictions_val = self._predictions_train = None

    @property
    def dropout(self):
        return self._dropout

    @dropout.setter
    def dropout(self, value):
        """ Changing value re-initialises LSTM model. """
        self._dropout = value
        self._lstm_model = None
        self._predictions_val = self._predictions_train = None

    @property
    def use_final_hidden_state(self):
        return self._use_final_hidden_state

    @use_final_hidden_state.setter
    def use_final_hidden_state(self, value):
        """ Changing value re-initialises LSTM model. """
        self._use_final_hidden_state = value
        self._lstm_model = None
        self._predictions_val = self._predictions_train = None

    @property
    def use_pre_lstm_fc_layer(self):
        return self._use_pre_lstm_fc_layer

    @use_pre_lstm_fc_layer.setter
    def use_pre_lstm_fc_layer(self, value):
        """ Changing value re-initialises LSTM model. """
        self._use_pre_lstm_fc_layer = value
        self._lstm_model = None
        self._predictions_val = self._predictions_train = None

    @property
    def init_weights(self):
        return self._init_weights

    @init_weights.setter
    def init_weights(self, value):
        """ Changing value re-initialises LSTM model. """
        self._init_weights = value
        self._lstm_model = None
        self._predictions_val = self._predictions_train = None

    @property
    def lstm_model(self):
        if self._lstm_model is None:
            if self.n_input_features > 1 and not self.use_pre_lstm_fc_layer:
                raise ValueError("use_pre_lstm_fc_layer=True is mandatory for n_input_features > 1: "
                                 "LSTMModel hardcodes the LSTM input dim to 1 when the pre-FC layer is off "
                                 "-- there is no multi-feature path without the projection.")
            self._lstm_model = LSTMModel(input_size=self.n_input_features, hidden_layer_size=self.hidden_lstm_layer_size,
                                         num_layers=self._n_lstm_layers, n_forecast_steps=self.forecast_horizon,
                                         dropout=self.dropout, use_pre_lstm_fc_layer=self.use_pre_lstm_fc_layer,
                                         use_final_hidden_state=self.use_final_hidden_state,
                                         use_hidden_states_across_forecast_steps=True,
                                         use_direction_head=self.lambda_cls > 0,
                                         use_vol_head=self.lambda_vol > 0,
                                         input_representation=self.input_representation,
                                         init_weights=self.init_weights)
            self._lstm_model.to(self.device)
            try:
                self._lstm_model = torch.compile(self._lstm_model)
            except RuntimeError as e:
                if self.verbose:
                    print(e)
                    print("Skipping compilation. This will not influence model operation.")
        return self._lstm_model

    @lstm_model.setter
    def lstm_model(self, value):
        self._lstm_model = value
        # set other properties based on model parameters:
        try:
            a = value.linear_1  # try accessing layer
            self._use_pre_lstm_fc_layer = True if (a is not None) else False
        except AttributeError:  # if not found
            self._use_pre_lstm_fc_layer = False
        self._hidden_lstm_layer_size = value.lstm.hidden_size
        self._n_lstm_layers = value.lstm.num_layers
        self._dropout = value.lstm.dropout
        # restore input_representation from the loaded module too -- without this, reconstructing a
        # predictor from a saved checkpoint (e.g. PredictorManager.instantiate_predictor, which never
        # passes input_representation explicitly) would silently keep the constructor default
        # ('ratio') even for a checkpoint actually trained on 'returns', corrupting predict()'s window
        # preparation with no error. Found 2026-07-26 while auditing why validated fixes never reached
        # production checkpoints (INSIGHT_ACTION_LOG.md §0.1).
        self._input_representation = value.input_representation
        # same class of bug for use_volume_feature (2026-07-26): whether the loaded model expects a
        # volume channel is directly readable from its own pre-FC layer's in_features (2 vs 1) -- no
        # new metadata needed. NOTE this restores the *flag* only; self._volume_series itself is live
        # data, not a model attribute, and can't be recovered this way -- PredictorManager.
        # instantiate_predictor must proactively resolve+pass it (see there), or predict() will raise
        # its own clear "use_volume_feature=True requires volume_series" error rather than silently
        # running on stale/missing data.
        self._use_volume_feature = bool(self._use_pre_lstm_fc_layer and value.linear_1.in_features > 1)
        self._predictions_val = self._predictions_train = None

    # important to allow methods of base-class to work:
    @property
    def nn_model(self):
        """ Link subclass model (LSTM) to base class. """
        return self.lstm_model

    def load_model_from_pt_file(self, file_path: str):
        """ Load LSTM model from .pt file. """
        self.lstm_model = torch.load(file_path, weights_only=False)

    def save_model_file(self, custom_save_directory: str = None, custom_title_identifier: str = None):
        """ Save model to LSTMPredictor.model_save_directory or provided custom_save_directory. """
        assert custom_save_directory is not None or self.model_save_directory is not None;
        "Either custom_save_directory needs to be passed to function or LSTMPredictor.model_save_directory needs to be defined!"
        save_path = custom_save_directory if custom_save_directory is not None else self.model_save_directory
        save_title = filemgmt.file_title(
            f"LSTM Model SR{self.sampling_rate_minutes} RW{self.rolling_window_size} FH{self.forecast_horizon} Layers{self.n_lstm_layers} Size{self.hidden_lstm_layer_size}{f' {custom_title_identifier}' if custom_title_identifier is not None else ''}",
            dtype_suffix=".pt")
        if self.verbose: print(f"Saving LSTM model to {save_path}/{save_title}")
        torch.save(self.lstm_model, save_path / save_title)


class TransformerPredictor(NNPredictor):
    """ Transformer-based stock price predictor framework. """
    def __init__(self,
                 # base class parameters:
                 preset_type: Literal['b1', 'b2', 'c1', 'c2', 'd1', 'd2', 'd3'] = None,
                 # allows for automatic inference of sampling_rate_minutes, daily_prediction_hour,
                 # predict_before_daily_prediction_hour, rolling_window_size and forecast_horizon
                 name: str = None,
                 sampling_rate_minutes: int = 15,  # data import parameters
                 price_csv_path: str = None,
                 price_series: pd.Series = None,
                 price_column: str = 'close',
                 date_column: str = 'date',
                 daily_prediction_hour: int = None,  # data preparation parameters
                 predict_before_daily_prediction_hour: bool = False,
                 rolling_window_size: int = 32,
                 forecast_horizon: int = 12,
                 validation_split: float = 0.2,
                 batch_size: int = 32,
                 forecast_step_loss_weight_range: [float, float] = (1, 0.7),  # eval parameter
                 use_mps_if_available: bool = False,  # training parameter
                 input_representation: Literal['ratio', 'returns'] = 'ratio',  # §6 input transform ablation axis
                 volume_series: pd.Series = None,      # aligned interpolated volume (multi-feature axis)
                 use_volume_feature: bool = False,

                 # transformer-specific parameters:
                 model_load_file_path: str = None,
                 hidden_transformer_layer_size: int = 256,
                 n_transformer_layers: int = 6,
                 n_transformer_heads: int = 8,
                 dropout: float = 0.3,
                 init_weights: bool = True,
                 use_start_token: bool = True,

                 # training parameters:
                 model_save_directory: str = None,
                 n_train_epochs: int = None,  # if set to some number, trains upon initialisation
                 lr_scheduler: Literal['step', 'plateau'] = 'plateau',
                 initial_lr: float = 0.001,
                 lambda_dir: float = 0.0,     # directional-agreement penalty weight (training objective only)
                 lambda_cls: float = 0.0,     # direction-classification-head BCE weight (training objective only)
                 lambda_vol: float = 0.0,     # signature symmetry only; model-level vol head NOT implemented (§4.3)
                 class_balanced: bool = True, # class-balance the BCE via pos_weight = (1-prior)/prior
                 weight_decay: float = 0.0,   # Adam L2 weight decay
                 step_scheduler_step_size: int = 40,
                 plateau_scheduler_factor: float = 0.5,
                 early_stopping_patience: int = 30,  # if 0 doesn't utilise early stopping
                 verbose=True,  # other parameters
                 evaluate_hit_rate_upon_training=True,  # can save run-time especially for short trainig procedures
                 ):
        super().__init__(price_csv_path=price_csv_path, price_series=price_series,
                         date_column=date_column,
                         price_column=price_column,
                         preset_type=preset_type, name=name, rolling_window_size=rolling_window_size,
                         forecast_horizon=forecast_horizon, sampling_rate_minutes=sampling_rate_minutes,
                         validation_split=validation_split,
                         daily_prediction_hour=daily_prediction_hour,
                         predict_before_daily_prediction_hour=predict_before_daily_prediction_hour,
                         batch_size=batch_size, forecast_step_loss_weight_range=forecast_step_loss_weight_range,
                         use_mps_if_available=use_mps_if_available,
                         input_representation=input_representation,
                         volume_series=volume_series,
                         use_volume_feature=use_volume_feature,
                         model_save_directory=model_save_directory,
                         n_train_epochs=n_train_epochs,
                         lr_scheduler=lr_scheduler,
                         initial_lr=initial_lr,
                         lambda_dir=lambda_dir,
                         lambda_cls=lambda_cls,
                         lambda_vol=lambda_vol,   # §4.3: threaded for constructor symmetry (Stage C
                         #        builds kwargs from STAGE_B_CONFIG_KEYS verbatim); the model-level
                         #        vol head is unimplemented and TransformerModel.run_epoch hard-raises
                         #        the moment lambda_vol > 0 is actually used, so it never runs inert.
                         class_balanced=class_balanced,
                         weight_decay=weight_decay,
                         step_scheduler_step_size=step_scheduler_step_size,
                         plateau_scheduler_factor=plateau_scheduler_factor,
                         early_stopping_patience=early_stopping_patience,
                         evaluate_hit_rate_upon_training=evaluate_hit_rate_upon_training,
                         verbose=verbose)
        self.verbose = verbose

        ### provided model parameters:
        self._hidden_transformer_layer_size = hidden_transformer_layer_size
        self._n_transformer_layers = n_transformer_layers
        self._n_transformer_heads = n_transformer_heads
        self._dropout = dropout
        self._init_weights = init_weights
        self._use_start_token = use_start_token

        # model placeholder and import:
        self._transformer_model = None
        if model_load_file_path is not None: self.load_model_from_pt_file(model_load_file_path)

        # eventually start training:
        if n_train_epochs is None:
            if verbose:
                print(
                    'No training epochs defined upon initialisation. Define n_train_epochs to start training procedure.')
        else:
            self.run_training()
            if verbose:
                print('Training finished. Plotting results for validation split:')
                self.plot_prediction_overview(day_slice=(0, 5))

    # if no name is provided, this method is called as str-representation:
    def describe(self):
        intro_str = "------------------- TransformerPredictor Instance -------------------\n\n"
        data_str = f"Data Attributes:\n- sampling rate: {self.sampling_rate_minutes} min (= {self.sampling_rate_minutes / 60} h = {self.sampling_rate_minutes /60 /14} d)\n- rolling window size: {self._rolling_window_size}\n- forecast horizon: {self._forecast_horizon}\n- daily prediction hour: {f'{self._daily_prediction_hour}:00\n- predicting at last observation before prediction hour: {self.predict_before_daily_prediction_hour}' if self.daily_prediction_hour is not None else 'None'}\n- validation split: {self._validation_split}\n- amount of training observations: {len(self.X_train)}\n- amount of validation observations: {len(self.X_val)}\n\n"
        model_str = f"Model Attributes:\n- hidden transformer layer size: {self.hidden_transformer_layer_size}\n- number of transformer layers: {self.n_transformer_layers}\n- number of transformer heads: {self.n_transformer_heads}\n- use learnable start token: {self.use_start_token}\n\n"
        if self.n_train_epochs is not None:
            training_str = f"Training Attributes:\n- final training loss: {self.loss_train}\n- final validation loss: {self.loss_val}\n- final training hit-rate: {self.hit_rate_train}\n- final validation hit-rate: {self.hit_rate_val}"
        else:
            training_str = "Model wasn't trained yet (or was imported)."
        return intro_str + data_str + model_str + training_str

    # model parameters:
    @property
    def hidden_transformer_layer_size(self):
        return self._hidden_transformer_layer_size

    @hidden_transformer_layer_size.setter
    def hidden_transformer_layer_size(self, value):
        """ Changing value re-initialises transformer model. """
        self._hidden_transformer_layer_size = value
        self._transformer_model = None
        self._predictions_val = self._predictions_train = None

    @property
    def n_transformer_layers(self):
        return self._n_transformer_layers

    @n_transformer_layers.setter
    def n_transformer_layers(self, value):
        """ Changing value re-initialises transformer model. """
        self._n_transformer_layers = value
        self._transformer_model = None
        self._predictions_val = self._predictions_train = None

    @property
    def dropout(self):
        return self._dropout

    @dropout.setter
    def dropout(self, value):
        """ Changing value re-initialises transformer model. """
        self._dropout = value
        self._transformer_model = None
        self._predictions_val = self._predictions_train = None

    @property
    def n_transformer_heads(self):
        return self._n_transformer_heads

    @n_transformer_heads.setter
    def n_transformer_heads(self, value):
        """ Changing value re-initialises transformer model. """
        self._n_transformer_heads = value
        self._transformer_model = None
        self._predictions_val = self._predictions_train = None

    @property
    def init_weights(self):
        return self._init_weights

    @init_weights.setter
    def init_weights(self, value):
        """ Changing value re-initialises transformer model. """
        self._init_weights = value
        self._transformer_model = None
        self._predictions_val = self._predictions_train = None

    @property
    def use_start_token(self):
        return self._use_start_token

    @use_start_token.setter
    def use_start_token(self, value):
        """ Changing value re-initialises transformer model. """
        self._use_start_token = value
        self._transformer_model = None
        self._predictions_val = self._predictions_train = None

    @property
    def transformer_model(self) -> TransformerModel:
        if self._transformer_model is None:
            self._transformer_model = TransformerModel(input_size=self.n_input_features,
                                                       hidden_layer_size=self.hidden_transformer_layer_size,
                                                       num_layers=self.n_transformer_layers,
                                                       n_heads=self.n_transformer_heads,
                                                       n_forecast_steps=self.forecast_horizon,
                                                       dropout=self.dropout,
                                                       init_weights=self.init_weights,
                                                       max_seq_len=self.rolling_window_size,
                                                       use_start_token=self.use_start_token,
                                                       use_direction_head=self.lambda_cls > 0,
                                                       input_representation=self.input_representation,)
            self._transformer_model.to(self.device)
            try:
                self._transformer_model = torch.compile(self._transformer_model)
            except RuntimeError as e:
                if self.verbose:
                    print(e)
                    print("Skipping compilation. This will not influence model operation.")
        return self._transformer_model

    @transformer_model.setter
    def transformer_model(self, value: TransformerModel):
        self._transformer_model = value
        # set other properties based on model parameters:
        try:
            b = value.start_token  # try accessing start token
            self._use_start_token = True if (b is not None) else False
        except AttributeError: self._use_start_token = False
        self._n_transformer_heads = value.n_heads
        self._hidden_transformer_layer_size = value.hidden_layer_size
        self._n_transformer_layers = value.transformer_encoder.num_layers
        # same restoration as LSTMPredictor.lstm_model's setter -- see that comment for why this
        # matters (2026-07-26, INSIGHT_ACTION_LOG.md §0.1). Note dropout is NOT restored here:
        # TransformerModel never keeps it as a plain attribute (only passed into the encoder/decoder
        # layer constructors), unlike LSTMModel's nn.LSTM.dropout.
        self._input_representation = value.input_representation
        # same use_volume_feature restoration as LSTMPredictor.lstm_model's setter -- TransformerModel
        # always builds linear_1 (never None), so no use_pre_lstm_fc_layer gating needed here.
        self._use_volume_feature = bool(value.linear_1.in_features > 1)

        # reset predictions:
        self._predictions_val = self._predictions_train = None

    # important to allow methods of base-class to work:
    @property
    def nn_model(self):
        """ Link subclass model (transformer) to base class. """
        return self.transformer_model

    def load_model_from_pt_file(self, file_path: str):
        """ Load transformer model from .pt file. """
        self.transformer_model = torch.load(file_path, weights_only=False)

    def save_model_file(self, custom_save_directory: str = None, custom_title_identifier: str = None):
        """ Save model to TransformerPredictor.model_save_directory or provided custom_save_directory. """
        assert custom_save_directory is not None or self.model_save_directory is not None;
        "Either custom_save_directory needs to be passed to function or LSTMPredictor.model_save_directory needs to be defined!"
        save_path = custom_save_directory if custom_save_directory is not None else self.model_save_directory
        save_title = filemgmt.file_title(
            f"Transformer Model SR{self.sampling_rate_minutes} RW{self.rolling_window_size} FH{self.forecast_horizon} Layers{self.n_transformer_layers} Size{self.hidden_transformer_layer_size} Heads{self.n_transformer_heads}{f' {custom_title_identifier}' if custom_title_identifier is not None else ''}",
            dtype_suffix=".pt")
        if self.verbose: print(f"Saving Transformer model to {save_path}/{save_title}")
        torch.save(self.transformer_model, save_path / save_title)


class ReplayPredictor:
    """
    Duck-typed RLTradingEnv predictor substitute (WALKFORWARD_RETRAIN_BENCHMARK_AGENDA.md §1.7's
    confirmed duck-typing contract: .name, .rolling_window_size, .sampling_rate_minutes,
    .predict_before_daily_prediction_hour, .forecast_horizon, .daily_prediction_hour,
    .predict(input_values, dtype=...)) that replays a precomputed, time-indexed potential series
    (evaluation.stitch_fold_predictions' output) instead of running live NN inference. Backtest-only
    research tool; never used in production, never imported by workflow.py, never registered with
    PredictorManager.

    Parameters
    ----------
    name : str
        Must be unique within an ensemble (AGENT_BENCHMARK_AGENDA.md §1.2's dict-key-collision
        precondition applies identically here).
    potential_series : pd.Series
        Output of evaluation.stitch_fold_predictions -- DatetimeIndex, potential = ratio - 1.0.
    rolling_window_size, sampling_rate_minutes, predict_before_daily_prediction_hour, forecast_horizon,
    daily_prediction_hour : as the matching real preset's values (agenda §1.9's table) -- these drive
        RLTradingEnv.get_predictor_input's window-slicing and observation_horizons_minutes/
        daily_prediction_hours, and must match the config the stitched series was actually produced
        from, or the "as-of" date convention silently stops lining up (agenda §7 item 7 checks this).
    """

    def __init__(self, name: str, potential_series: pd.Series,
                rolling_window_size: int, sampling_rate_minutes: int,
                forecast_horizon: int, daily_prediction_hour: int,
                predict_before_daily_prediction_hour: bool = True):
        self.name = name
        self._potential_series = potential_series.sort_index()
        self.rolling_window_size = rolling_window_size
        self.sampling_rate_minutes = sampling_rate_minutes
        self.forecast_horizon = forecast_horizon
        self.daily_prediction_hour = daily_prediction_hour
        self.predict_before_daily_prediction_hour = predict_before_daily_prediction_hour

    @property
    def coverage_start(self) -> pd.Timestamp:
        return self._potential_series.index[0]

    @property
    def coverage_end(self) -> pd.Timestamp:
        return self._potential_series.index[-1]

    def predict(self, input_values: pd.Series, input_dates=None, dtype: str = 'numpy',
               return_tendency: bool = False):
        """
        Mirrors NNPredictor.predict's (input_values, dtype) -> (prices, dates) contract closely enough
        for RLTradingEnv.compute_predicted_prices to consume unchanged. `input_values` is the REAL,
        price-series-derived trailing window RLTradingEnv.get_predictor_input already sliced (its own
        values are ignored beyond .iloc[-1], the reference price, and .index[-1], the lookup key --
        this predictor never runs real inference, it looks up a precomputed answer).

        Raises
        ------
        ValueError
            If input_values.index[-1] is before coverage_start (the walk-forward burn-in period) or
            after coverage_end (the tail-truncation gap) -- i.e. outside the stitched series' range
            entirely. Deliberately the same exception type RLTradingEnv.get_predictor_input raises for
            rolling-window infeasibility, so the same try/except pattern handles both uniformly.

        Notes
        -----
        Lookup is as-of (last known value at or before `today`), NOT an exact-date match. This matters
        for the d-category presets (weekly-cadence val samples, agenda §1.9's table): RLTradingEnv
        steps DAILY regardless of a predictor's own category cadence (a real LSTMPredictor's rolling
        window re-slices off `self.price_series` at any "today", refreshing daily even though its
        *training* series was weekly-sampled) -- discovered live, this session, when an exact-match
        lookup silently dropped a d-category ReplayPredictor from the ensemble on ~80% of daily steps
        (only the weekly val dates matched exactly), desyncing the ensemble's observation length. As-of
        lookup replays "the most recently walk-forward-retrained fold's own stance, held until the next
        fold's validation sample supersedes it" -- the closest available reconstruction given
        walk_forward_validate discards each fold's trained model after scoring it (only
        predictions_val/dates_val survive), not a full re-inference at every calendar day.
        """
        today = pd.Timestamp(input_values.index[-1])
        if today < self.coverage_start or today > self.coverage_end:
            raise ValueError(
                f"ReplayPredictor {self.name!r}: no stitched walk-forward prediction for {today} "
                f"(coverage: {self.coverage_start} to {self.coverage_end}).")
        ratio = self._potential_series.asof(today) + 1.0
        reference_price = float(input_values.iloc[-1])
        final_price = reference_price * ratio
        # ONLY the final element is ever read by compute_predicted_potentials (prices.iloc[-1]) --
        # intermediate steps are a placeholder path, not a real forecast, and must never be read by
        # any other code path.
        prices = np.linspace(reference_price, final_price, self.forecast_horizon + 1)[1:]
        dates = pd.date_range(today + pd.Timedelta(minutes=self.sampling_rate_minutes),
                              periods=self.forecast_horizon,
                              freq=f"{self.sampling_rate_minutes}min")
        if dtype == 'numpy':
            return prices, np.asarray(dates)
        return pd.Series(data=prices, index=dates)


class PredictorManager:
    """
    A class to manage predictor instances by storing their attributes and related file.
    Automatically infers validation hit-rate, training hit-rate, architecture, rolling window size,
    forecast horizon size, and preset_type (e.g., B1, C2) from the file title when adding predictors.
    """

    # Plausibility ceiling for a checkpoint's validation hit rate (2026-07-22 finding): this project's
    # own literature calibration (DIRECTION_SIGNAL_INVESTIGATION.md) puts the honest ceiling for
    # price-only next-step direction prediction at ~0.53-0.70 ValHR; anything above is a red flag for
    # leakage, not skill. Found live via a checkpoint directory (working_dir_pred_manager) that had
    # been pruned of 95 pre-Phase-1-leakage-fix checkpoints (ValHR 0.85-1.00) getting silently
    # repopulated by iCloud Drive sync restoring a stale cloud copy -- directory hygiene alone is not
    # durable in an iCloud-synced repo, so this check exists to make checkpoint loading itself robust
    # to that regardless of what ends up sitting in the directory.
    IMPLAUSIBLE_VAL_HR_THRESHOLD = 0.75

    def __init__(self, data_manager: StockPriceDataManager = None, initialisation_dir: Path = None, **initialisation_kwargs):
        """
        Initializes the PredictorManager with an optional data manager.

        Parameters:
        ----------
        data_manager : StockPriceDataManager, optional
            An instance of StockPriceDataManager to handle stock data (default is None).
        """
        # Initialize the data manager
        self.data_manager = data_manager
        # A dictionary to store predictors with their attributes
        self.predictors = {}
        # Preset dictionary for preset_type inference
        self.preset_type_dict = {  # sampling_r_min, pred_h, pred_before_h, rw_size, fh_size
            'b1': (60, 16, True, 42, 14),
            'b2': (60, 16, True, 70, 14),
            'c1': (60 * 14, 16, True, 15, 3),  # 14h business day duration (8-22)
            'c2': (60 * 14, 16, True, 40, 5),
            'd1': (60 * 14 * 5, 16, True, 4 * 4, 2),  # 5d business week duration (mo-fr)
            'd2': (60 * 14 * 5, 16, True, 6 * 4, 3),
            'd3': (60 * 14 * 5, 16, True, 48, 6),
        }

        # add predictors from directory if provided:
        if initialisation_dir is not None:
            self.add_predictors_from_dir(initialisation_dir, **initialisation_kwargs)

    def describe_preset_types(self) -> str:
        """
        Summarizes and describes all preset configurations stored in the preset_type_dict attribute.

        The method generates a detailed string representation for each preset, containing various configuration parameters, such as sampling rate, rolling window size, forecast horizon, and prediction time. It dynamically determines the appropriate time units (e.g., minutes, hours, days, weeks) based on the sampling rate, and scales other parameters accordingly.

        Returns
        -------
        str
            A formatted string detailing all preset configurations, including calculated values and descriptions.
        """
        output_str = "Preset Details:\n\n"

        for preset_name, (
        sampling_rate, prediction_hour, _, rolling_window, forecast_horizon) in self.preset_type_dict.items():
            # Scale sampling rate to appropriate time units
            if sampling_rate < 60:
                rate_value = sampling_rate
                rate_unit = "minute(s)"
            elif sampling_rate < 60 * 14:  # 14h business day duration (8-22)
                rate_value = sampling_rate // 60
                rate_unit = "hour(s)"
            elif sampling_rate < 60 * 14 * 5:  # 5d business week duration (mo.-fr.)
                rate_value = sampling_rate // (60 * 14)
                rate_unit = "day(s)"
            else:
                rate_value = sampling_rate // (60 * 14 * 5)
                rate_unit = "week(s)"

            # Formatted output for the preset
            output_str += f"Preset '{preset_name}':\n"
            output_str += f"  - Sampling Rate: {rate_value} {rate_unit}\n"
            output_str += f"  - Rolling Window Size: {rolling_window * rate_value} {rate_unit}\n"
            output_str += f"  - Forecast Horizon: {forecast_horizon * rate_value} {rate_unit}\n"
            output_str += f"  - Prediction Time: {prediction_hour}.00\n\n"

        return output_str

    def add_predictor(self, name: str = None, file_path: str = None, architecture: str = None, preset_type: str = None):
        """
        Adds a predictor instance and automatically extracts its attributes.
        If `preset_type` or `architecture` is specified, it overrides the inferred values.

        :param name: (Optional) The name of the predictor. If not provided, it is inferred.
        :param file_path: The file path of the predictor file.
        :param architecture: The predictor architecture (e.g., 'LSTM' or 'Transformer'). Overrides inference.
        :param preset_type: (Optional) The predictor preset_type (e.g., B1, C2). Overrides inference.
        """
        if not file_path:
            raise ValueError("File path must be provided to add a predictor.")

        file_name = Path(file_path).name

        # Extract training hit rate and validation hit rate
        train_hr, val_hr = self._extract_hit_rates(file_name)

        # Defensive skip: a checkpoint with an implausibly high validation hit rate is a leakage/
        # contamination red flag, not a genuinely skilled model (see IMPLAUSIBLE_VAL_HR_THRESHOLD's
        # docstring for the incident that motivated this). Skip rather than silently let it dominate
        # any downstream ranking/backtest -- directory hygiene (e.g. pruning old artifacts) is not a
        # durable substitute for this check in an iCloud-synced repo.
        if val_hr is not None and val_hr > self.IMPLAUSIBLE_VAL_HR_THRESHOLD:
            print(f"Skipping {file_name}: ValHR {val_hr:.4f} exceeds the "
                 f"{self.IMPLAUSIBLE_VAL_HR_THRESHOLD} plausibility ceiling (likely leakage-era "
                 f"checkpoint, not genuine skill).")
            return

        # Extract rolling window size and forecast horizon size from the file name
        sr_minutes, rw_size, fh_size = self._extract_sr_rw_fh(file_name)

        # Infer architecture type (e.g., LSTM, Transformer) if not explicitly provided
        inferred_architecture = architecture if architecture else self._infer_architecture(file_name)

        # Infer preset_type if not explicitly provided
        inferred_preset_type = preset_type if preset_type else self._infer_preset_type(sr_minutes, rw_size, fh_size)

        # Defensive skip: a .pt file whose SR/RW/FH match no known preset yields inferred_preset_type
        # is None, which would then crash on .lower() below. This is a real hazard once Stage B (or a
        # future preset redefinition) produces non-preset-matching checkpoints: pred_manager is built
        # at workflow.py module level, so an AttributeError here would crash the whole app at import
        # time. Skip such files rather than crash (agenda 2e.2 / 6b).
        if inferred_preset_type is None:
            print(f"Skipping {file_name}: SR/RW/FH match no known preset.")
            return

        # Infer the predictor name
        inferred_name = self._infer_predictor_name(
            inferred_architecture,
            val_hr,
            inferred_preset_type.lower()
        )

        # Use the provided name or the inferred name
        final_name = name if name else inferred_name

        # Add the predictor details to the dictionary
        if final_name:  # Avoid adding predictors without valid names
            self.predictors[final_name] = {
                "name": final_name,
                "file_path": file_path,
                "training_hit_rate": train_hr,
                "validation_hit_rate": val_hr,
                "sampling_rate_minutes": sr_minutes,
                "rolling_window_size": rw_size,
                "forecast_horizon_size": fh_size,
                "architecture": inferred_architecture,
                "preset_type": inferred_preset_type.lower(),
            }

    def add_predictors_from_dir(self, dir_path: str, recursive: bool = True,
                                not_older_than_n_days: int = None,
                                exclude_files_before: pd.Timestamp = None,):
        """
        Adds predictor files from the specified directory to the processing pipeline. Filters files based on the date encoded in the file name.

        Parameters
        ----------
        dir_path : str
            Path to the directory containing predictor files.
        recursive : bool, optional
            Whether to traverse directories recursively to locate `.pt` files. Defaults to True.
        not_older_than_n_days : int, optional
            Filters out files older than this many days. Overrides `exclude_files_before` if both are provided.
        exclude_files_before : pandas.Timestamp, optional
            Skips files with dates earlier than this timestamp.
        """
        if not_older_than_n_days is not None:  # Derive exclude_files_before from 'not_older_than_n_days'
            exclude_files_before = pd.Timestamp.now() - pd.Timedelta(days=not_older_than_n_days)
            # overwrites exclude_files_before

        dir_path = Path(dir_path)

        if not dir_path.is_dir():
            raise ValueError(f"{dir_path} is not a valid directory.")

        # Define the pattern to search for `.pt` files
        pattern = "**/*.pt" if recursive else "*.pt"

        # Traverse the directory and find all .pt files
        for file_path in dir_path.glob(pattern):
            # Extract the date from the first 10 characters of the file name
            file_name = Path(file_path).name
            try:
                file_date = datetime.strptime(file_name[:10], "%Y-%m-%d")
            except ValueError:
                print(f"Invalid date format in file name: {file_name[:10]}\nSkipping...")
                continue
            
            if exclude_files_before is not None:  # skip files before threshold timestamp
                if file_date <= exclude_files_before: continue
            
            self.add_predictor(file_path=str(file_path))

    def get_predictor(self, name: str) -> dict:
        """
        Retrieves a predictor by its name.

        :param name: The name of the predictor.
        :return: The predictor dictionary or None if not found.
        """
        return self.predictors.get(name)

    def get_predictors_by_type_sorted(self, architecture: str = None, preset_type: str = None,
                                      return_instances: bool = True, k_best: int = None,
                                      **instantiation_kwargs) -> Union[list[dict], list[NNPredictor]]:
        """
        Retrieves a list of predictors filtered and sorted by validation hit rate.

        Parameters
        ----------
        architecture : str, optional
            The architecture to filter predictors by. If None, filters are not applied based on architecture.
        preset_type : str, optional
            The preset type to filter predictors by. If None, filters are not applied based on preset type.
        return_instances : bool, optional
            Whether to return instantiated predictors. If True, predictors are instantiated; otherwise, their metadata is returned.
        k_best : int, optional
            The maximum number of top predictors to return based on validation hit rate. If None, all predictors are returned.
        instantiation_kwargs : dict, optional
            Additional keyword arguments passed to the predictor instantiation process.

        Returns
        -------
        list of dict or list of NNPredictor
            A list of predictors either as dictionaries with metadata or as instantiated NNPredictor objects, depending on the value of `return_instances`.
        """
        # Filter predictors
        filtered = [
            predictor for predictor in self.predictors.values()
            if (not architecture or predictor['architecture'] == architecture)
               and (not preset_type or predictor['preset_type'] == preset_type.lower())
        ]
        if len(filtered) == 0: return []
        # Sort predictors by validation hit rate in descending order
        pred_dict_list = sorted(filtered, key=lambda x: x["validation_hit_rate"], reverse=True)
        if k_best is not None: pred_dict_list = pred_dict_list[:k_best]

        # either instantiate predictors and return list or return dict
        if return_instances:
            pred_list = []
            for pred_dict in pred_dict_list:
                pred_list.append(self.instantiate_predictor(pred_dict['name'],
                                                            **instantiation_kwargs))
            return pred_list
        else:
            return pred_dict_list

    def instantiate_predictor(self, name: str, **predictor_kwargs) -> NNPredictor:
        """
        Instantiates a predictor object based on the specified name and architecture. Automatically resolves the associated time-series data based on the preset category and initializes either an LSTM or Transformer predictor.

        Parameters
        ----------
        name : str
            Name of the predictor to be instantiated. This name is used to fetch the predictor's configuration from the system.
        predictor_kwargs : dict
            Additional keyword arguments to pass to the constructor of the predictor during instantiation.

        Returns
        -------
        NNPredictor
           """
        if self.data_manager is None: raise ValueError(
            "self.data_manager required for automatic predictor instantiation.")

        # infer properties:
        predictor_dict = self.get_predictor(name)
        if predictor_dict is None:
            raise ValueError(f"Predictor {name} not found.")
        architecture = predictor_dict['architecture']
        preset_category = predictor_dict['preset_type'][0]  # first letter indicates time resolution
        price_series = self._resolve_price_series(preset_category)

        # Proactively resolve a candidate volume_series (2026-07-26): whether a given checkpoint
        # actually needs it can only be determined AFTER the model file is loaded (lstm_model/
        # transformer_model's setters restore use_volume_feature from the loaded module's own
        # architecture, since that's the only place it's recorded) -- but volume_series itself is
        # live data, not something recoverable from the checkpoint, so it must already be available
        # at construction time for a volume-trained checkpoint to reconstruct correctly. Harmless for
        # checkpoints that don't need it (the attribute is simply never consulted). An explicit
        # volume_series in predictor_kwargs still wins via the merge below.
        default_kwargs = {}
        try:
            volume_series = self._resolve_volume_series(preset_category)
            # Clip BOTH series to their common coverage (2026-08-09). The price series carries scraped
            # intraday rows while volume is built from daily AlphaVantage data only, so price structurally
            # runs ~1 trading day ahead of volume. `align_primary_secondary` deliberately refuses to
            # silently intersect (that would move the val-block boundary depending on which feature set is
            # in use -- a real cross-config comparability leak), so an unaligned pair is a hard ValueError.
            # That makes every volume-feature predictor (d1/d2/d3) un-trainable whenever price is fresher
            # than volume -- reproduced live: all 6 d-preset seed replicates failed with "1 primary
            # timestamps missing from the secondary series" until the two were clipped. Clipping here,
            # symmetrically and before construction, keeps the strict downstream guard intact (both series
            # genuinely share an index) rather than weakening it, and is a no-op when they already align.
            price_end, volume_end = price_series.index.max(), volume_series.index.max()
            if price_end != volume_end:
                common_end = min(price_end, volume_end)
                price_series = price_series.loc[:common_end]
                volume_series = volume_series.loc[:common_end]
            default_kwargs['volume_series'] = volume_series
        except ValueError:
            pass  # no volume series available for this category/data_manager -- fine if not needed
        merged_kwargs = {**default_kwargs, **predictor_kwargs}

        if architecture == 'LSTM':
            return LSTMPredictor(model_load_file_path=predictor_dict['file_path'],
                                 price_series=price_series,
                                 preset_type=predictor_dict['preset_type'],
                                 name=name,
                                 verbose=False,
                                 **merged_kwargs
                                 )
        elif architecture == 'Transformer':
            return TransformerPredictor(model_load_file_path=predictor_dict['file_path'],
                                        price_series=price_series,
                                        preset_type=predictor_dict['preset_type'],
                                        name=name,
                                        verbose=False,
                                        **merged_kwargs
                                        )
        else:
            raise ValueError(f"Invalid architecture: {architecture}, has to be one of 'LSTM' or 'Transformer'.")

    def fine_tune_predictors(self,
                             architectures_to_finetune: [str], types_to_finetune: [str],
                             finetune_working_directory: Union[Path, str],
                             train_epochs: int = 200, early_stopping_patience: int = 10,
                             verbose_training: bool = True, custom_step_loss_weight_range: tuple = None,
                             ):
        """
        Fine-tune the best predictors (based on val. HR) of each provided architecture and type.

        Parameters
        ----------
        architectures_to_finetune : list of str
            List of architectures to fine-tune predictors for.
        types_to_finetune : list of str
            List of preset types to fine-tune predictors for.
        finetune_working_directory : Union[Path, str]
            Directory to save the fine-tuned models.
        train_epochs : int, optional
            Number of epochs to train the model, default is 200.
        early_stopping_patience : int, optional
            Number of epochs for early stopping patience, default is 10.
        verbose_training : bool, optional
            If True, enables verbose output during training, default is True.
        custom_step_loss_weight_range : tuple, optional
            Custom range for the forecast step loss weights, if applicable, default is None.
        """
        for architecture, preset in product(architectures_to_finetune, types_to_finetune):
            print("\nFine-tuning best predictor for architecture:\t\t", architecture, "\tand preset type:\t\t", preset,
                  "")
            # instantiate predictor:
            try:
                instance = \
                    self.get_predictors_by_type_sorted(architecture=architecture, preset_type=preset, return_instances=True,
                                                       k_best=1, )[0]
            except (IndexError, ValueError):
                print('No predictor found!')
                continue

            # set training parameters
            instance.model_save_directory = finetune_working_directory
            instance.verbose = verbose_training
            if custom_step_loss_weight_range is not None: instance.forecast_step_loss_weight_range = custom_step_loss_weight_range
            print(f"Training with forecast_step_loss_weight_range:\t\t{instance.forecast_step_loss_weight_range}\n")

            # run training:
            instance.run_training(custom_n_epochs=train_epochs, custom_early_stopping_patience=early_stopping_patience)

        print(
            f"All fine-tuned models have been saved to:\t\t{finetune_working_directory}\nConsider moving such to a structured location.")

    def _resolve_price_series(self, preset_category: str) -> pd.Series:
        """
        Resolves the interpolated price series associated with a preset category ('b', 'c' or 'd')
        via self.data_manager. Shared by instantiate_predictor and train_fresh_predictors.
        """
        if self.data_manager is None: raise ValueError(
            "self.data_manager required to resolve a price series.")
        if preset_category == 'b':
            # Phase 3.1: prefer the real intraday archive once it exists; fall back to the synthetic
            # interpolation only while the archive is still empty/too young (see
            # PHASE3_1_INTRADAY_DATA_AGENDA.md §7's commissioning period). This fallback is
            # deliberately loud, not silent (agenda §6's "never fail silently" rule):
            try:
                return self.data_manager.b_real_intraday_prices
            except ValueError:
                print("WARNING: intraday archive empty/unavailable -- b1/b2 falling back to synthetic "
                      "60min-interpolated data (PHASE3_1_INTRADAY_DATA_AGENDA.md §3.2, §7).")
                return self.data_manager.b_interp_prices
        elif preset_category == 'c':
            return self.data_manager.c_interp_prices
        elif preset_category == 'd':
            return self.data_manager.d_interp_prices
        else:
            raise ValueError(f"Invalid preset category: {preset_category}, has to be one of 'b', 'c' or 'd'.")

    def _resolve_volume_series(self, preset_category: str) -> pd.Series:
        """
        Resolves the interpolated volume series associated with a preset category ('b', 'c' or 'd')
        via self.data_manager. Mirrors _resolve_price_series; used by instantiate_predictor (2026-07-26)
        to reconstruct checkpoints trained with use_volume_feature=True -- unlike input_representation/
        dropout, volume_series is live data that can't be recovered from the loaded model object, so it
        must be resolved and supplied proactively at construction time.
        """
        if self.data_manager is None: raise ValueError(
            "self.data_manager required to resolve a volume series.")
        if preset_category == 'b':
            return self.data_manager.b_interp_volume
        elif preset_category == 'c':
            return self.data_manager.c_interp_volume
        elif preset_category == 'd':
            return self.data_manager.d_interp_volume
        else:
            raise ValueError(f"Invalid preset category: {preset_category}, has to be one of 'b', 'c' or 'd'.")

    def train_fresh_predictors(self, architectures: [str], presets: [str],
                               save_directory: Union[Path, str],
                               train_epochs: int = 200, early_stopping_patience: int = 10,
                               verbose_training: bool = True, **predictor_kwargs):
        """
        Train new, randomly-initialised predictors (no warm start) for each architecture/preset
        combination and save them to save_directory.

        Use this to bootstrap SAVED_MODELS after a scheme change that invalidates existing checkpoints
        (e.g. Phase 1: old models were fit under global z-score normalisation with a randomised,
        overlapping-window train/val split; both are now semantically incompatible with the new
        per-window ratio-normalised, fixed-gap-split pipeline). Unlike fine_tune_predictors, this does
        not warm-start from an existing "best" model -- warm-starting into a different input-scaling
        scheme is worse than random init, and the old "best" selection (by ValHR) is itself invalid
        under the new scheme.

        Parameters
        ----------
        architectures : list of str
            Architectures to train, e.g. ['LSTM'].
        presets : list of str
            Preset types to train, e.g. ('b1', 'b2', 'c1', 'c2', 'd1', 'd2', 'd3').
        save_directory : Union[Path, str]
            Directory to save the freshly-trained models to.
        train_epochs : int, optional
            Number of epochs to train each model for, default is 200.
        early_stopping_patience : int, optional
            Number of epochs for early stopping patience, default is 10.
        verbose_training : bool, optional
            If True, enables verbose output during training, default is True.
        predictor_kwargs : dict, optional
            Additional keyword arguments passed to the predictor constructor (e.g. hidden layer sizes).
        """
        for architecture, preset in product(architectures, presets):
            print("\nTraining fresh predictor for architecture:\t\t", architecture, "\tand preset type:\t\t", preset, "")
            price_series = self._resolve_price_series(preset[0])
            cls = LSTMPredictor if architecture == 'LSTM' else TransformerPredictor
            instance = cls(preset_type=preset, price_series=price_series,
                           model_save_directory=save_directory, verbose=verbose_training, **predictor_kwargs)
            instance.run_training(custom_n_epochs=train_epochs,
                                  custom_early_stopping_patience=early_stopping_patience)

        print(f"All freshly-trained models have been saved to:\t\t{save_directory}")

    def _infer_predictor_name(self, architecture: str, val_hr: float, preset_type: str):
        """
        Infers the name of the predictor by combining its type and other details.

        :param architecture: The predictor architecture (e.g., LSTM, Transformer).
        :param val_hr: Validation hit rate.
        :param preset_type: The preset_type suffix (e.g., "b1", "c2").
        :return: Inferred name for the predictor.
        """
        name_components = [architecture]
        if preset_type:
            name_components.append(preset_type.lower())
        if val_hr:
            name_components.append(f"ValHR{val_hr:.4f}")
        return "_".join(name_components)

    @staticmethod
    def _extract_hit_rates(file_name: str):
        """
        Extracts training hit-rate and validation hit-rate from the file name.

        :param file_name: The file name of the predictor.
        :return: A tuple containing (training_hit_rate, validation_hit_rate).
        """
        match = re.search(r"TrainHR([0-9.]+)\s+ValHR([0-9.]+)(?:\s|$|\.)", file_name)
        if match:
            train_hr = float(match.group(1))
            val_hr = float(match.group(2))
            return train_hr, val_hr
        return None, None

    @staticmethod
    def _extract_sr_rw_fh(file_name: str):
        """
        Extracts sampling rate (SR), rolling window size (RW) and forecast horizon size (FH) from the file name.

        :param file_name: The file name of the predictor.
        :return: A tuple (sampling_rate_minutes, rolling_window_size, forecast_horizon_size).
        """
        match = re.search(r"SR(\d+)\s*RW(\d+)\s*FH(\d+)", file_name)
        if match:
            sr_minutes = int(match.group(1))
            rw_size = int(match.group(2))
            fh_size = int(match.group(3))
            return sr_minutes, rw_size, fh_size
        return None, None, None

    @staticmethod
    def _infer_architecture(file_name: str):
        """
        Infers the architecture (e.g., LSTM, Transformer) from the file name.

        :param file_name: Name of the file, which may include the predictor architecture keyword.
        :return: The inferred architecture (e.g., LSTM, Transformer) or 'Unknown'.
        """
        if "LSTM" in file_name.upper():
            return "LSTM"
        elif "TRANSFORMER" in file_name.upper():
            return "Transformer"
        return "Unknown"

    def _infer_preset_type(self, sr_minutes: int = None, rw_size: int = None, fh_size: int = None):
        """
        Infers the predictor preset_type (e.g., B1, C2) using sampling rate minutes, rolling window size and forecast horizon size.
        """
        if sr_minutes is not None and rw_size is not None and fh_size is not None:
            for preset_type, (
                    preset_sr, daily_hour, predict_before, preset_rw, preset_fh) in self.preset_type_dict.items():
                if sr_minutes == preset_sr and rw_size == preset_rw and fh_size == preset_fh:
                    return preset_type
        return None


######################### Predictor parametrisation auxiliary fucntions #########################
# Fixed key set produced by evaluation.subgroup_direction_report (§2-§3): used both to flatten a
# report into harness row columns and to default those same columns to NaN on a failed config, so
# the CSV schema stays stable across rows either way.
DIRECTION_DIAGNOSTIC_SUBGROUP_KEYS = tuple(
    f'{stat} {group}'
    for group in ('ma_flip', 'continuation', 'large_move', 'small_move')
    for stat in ('AUC', 'n', 'HR', 'Base', 'Edge')
)


def predictor_parametrisation_loop(predictor_class: NNPredictor,
                                   evaluate_hit_rate=False,
                                   n_train_epochs: int = 50,
                                   early_stopping_patience: int = 15,
                                   sort_metric: Literal['Train Loss', 'Val Loss', 'Train HR', 'Val HR'] = None,
                                   print_progress: bool = True,
                                   # --- Stage B additions (all defaulted to legacy behaviour): ---
                                   n_repeats: int = 1,                  # seed repeats per config
                                   base_seed: int = None,               # torch/numpy seeding; None = no seeding (legacy)
                                   results_csv_path: Union[Path, str] = None,   # incremental crash-safe persistence
                                   record_naive_baseline: bool = True,  # naive/always-up baseline columns
                                   record_direction_diagnostics: bool = True,  # Dir AUC/Bal Acc/subgroup columns (§3.2)
                                   evaluate_train_metrics: bool = True, # False skips predictions_train (halves eval cost)
                                   catch_errors: bool = True,           # failed config -> error row, not crash
                                   **param_grid_and_constants):
    """
    Hyperparameter search loop for a NNPredictor-type class. Provide class, not an instance!

    Automatically infers parameter grid from provided keyword arguments: a value that is a *list*
    is a swept axis; everything else is a constant. NOTE (pre-existing trap, agenda 2a): grid
    detection is ``isinstance(v, list)`` only -- a ``tuple`` (e.g. forecast_step_loss_weight_range=
    (1, 0.7)) is treated as a constant, and a ``pd.Series`` (price_series) is safely constant. Passing
    ``forecast_step_loss_weight_range=[1, 0.7]`` would silently sweep two scalar "configs" 1 and 0.7
    and crash downstream -- pass loss weight ranges as tuples.

    Sweeping rolling_window_size / forecast_horizon requires NOT passing ``preset_type`` (a given
    preset overrides RW/FH entirely, NNPredictor.__init__); supply the category frame instead
    (sampling_rate_minutes, daily_prediction_hour, predict_before_daily_prediction_hour). The
    Stage B ``run_stage_b_sweep`` driver encodes that frame for you.

    Stage B parameters
    ------------------
    n_repeats : int
        Number of seed repeats per config. Each repeat re-seeds torch/numpy with base_seed + r.
    base_seed : int, optional
        If set, torch/numpy are seeded (base_seed + repeat_index) before each construction, making
        d-category rankings reproducible. None (default) preserves the legacy unseeded behaviour.
    results_csv_path : Path or str, optional
        If set, every completed row is appended to this CSV immediately (crash-safe), and a
        ``.constants.json`` sidecar describing the constant params is written once.
    record_naive_baseline : bool
        Add Naive Val Loss / Val Loss vs Naive / Naive Val HR / Always-Up Val HR / Pred-Up Share
        columns. These are computed from the plain loss_criterion / raw Y_val and are therefore
        uncontaminated by lambda_dir (agenda 0.2, 7.2). Also gates the §3.2 direction-diagnostic
        columns below (cost-symmetry pattern; all computed from predictions_val already in memory).
    record_direction_diagnostics : bool
        Add Dir AUC / Dir AUC SE / Bal Acc / Pred Std Ratio / Train Prior / Pos Weight and the
        flattened subgroup_direction_report columns (AUC/n/HR/Base/Edge x ma_flip, continuation,
        large_move, small_move) -- DIRECTION_SIGNAL_INVESTIGATION.md §2-§3. Only takes effect when
        record_naive_baseline is also True (same block; trivial marginal cost either way).
    evaluate_train_metrics : bool
        False skips the ~2,300-sample batch-1 predictions_train pass (dominant fixed cost for b/c),
        writing NaN into Train Loss / Train HR.
    catch_errors : bool
        On True, a failing config yields an error row (Error populated, metrics NaN) and the loop
        continues, rather than aborting a multi-hour sweep.

    Provide lists of values for parameters to vary, and single values for constants.
    """
    # Identify grid parameters (iterables) and constant parameters
    grid_params = {k: v for k, v in param_grid_and_constants.items() if isinstance(v, list)}
    constant_params = {k: v for k, v in param_grid_and_constants.items() if k not in grid_params}

    if sort_metric is not None and ('HR' in sort_metric) and not evaluate_hit_rate:
        print(
            f"Specified sort metric {sort_metric} requires hit-rate evaluation. Overriding evaluate_hit_rate=True!")
        evaluate_hit_rate = True

    results_csv_path = Path(results_csv_path) if results_csv_path is not None else None
    if results_csv_path is not None:
        results_csv_path.parent.mkdir(parents=True, exist_ok=True)
        # self-describing sidecar: scalar constants verbatim, non-serialisable ones (pd.Series, Path)
        # recorded as a truncated repr so a sweep CSV stays interpretable months later.
        sidecar = {'_harness_settings': {'predictor_class': predictor_class.__name__,
                                         'evaluate_hit_rate': evaluate_hit_rate,
                                         'n_train_epochs': n_train_epochs,
                                         'early_stopping_patience': early_stopping_patience,
                                         'n_repeats': n_repeats, 'base_seed': base_seed,
                                         'record_naive_baseline': record_naive_baseline,
                                         'record_direction_diagnostics': record_direction_diagnostics,
                                         'evaluate_train_metrics': evaluate_train_metrics},
                   '_grid_axes': {k: [str(x) for x in v] for k, v in grid_params.items()},
                   '_constants': {}}
        for k, v in constant_params.items():
            try:
                json.dumps(v); sidecar['_constants'][k] = v
            except (TypeError, ValueError):
                sidecar['_constants'][k] = repr(v)[:200]
        results_csv_path.with_suffix('.constants.json').write_text(json.dumps(sidecar, indent=2, default=str))

    result_array = []  # list of row dicts

    def _write_incremental(row_dict):
        if results_csv_path is not None:
            row_df = pd.DataFrame([row_dict])
            if results_csv_path.exists():
                # Align to the existing file's column order before appending. to_csv(mode='a',
                # header=False) writes positionally, not by column name -- if a later call to
                # the same results_csv_path swept a different set of params as grid vs constant
                # (e.g. lambda_cls/dropout as a list in one call, as scalars in another), row_dict
                # would have a different key set/order than the file's header, and values would
                # silently land under the wrong column names. Reindexing makes append always safe.
                existing_cols = pd.read_csv(results_csv_path, nrows=0).columns
                extra = [c for c in row_df.columns if c not in existing_cols]
                if extra:
                    print(f"Warning: dropping columns not in {results_csv_path.name}'s existing header: {extra}")
                row_df = row_df.reindex(columns=existing_cols)
            row_df.to_csv(results_csv_path, mode='a', header=not results_csv_path.exists(), index=False)

    # all possible ordered tuples of grid parameters (one empty tuple if no axes):
    all_configs = list(product(*grid_params.values()))
    n_configs = len(all_configs)
    for config_ind, config in enumerate(all_configs):
        params = dict(zip(grid_params.keys(), config))

        for r in range(n_repeats):
            if print_progress:
                rep_str = f" (repeat {r + 1}/{n_repeats})" if n_repeats > 1 else ""
                print(f"--------- Training Config {config_ind + 1} / {n_configs}{rep_str} ---------")

            seed = None
            if base_seed is not None:
                seed = base_seed + r
                torch.manual_seed(seed)
                np.random.seed(seed)

            # row skeleton: swept params first (legacy column order), then Seed / Repeat.
            row = dict(params)
            # Structural fix for the "unrecorded constant" bug: a constant passed as a bare
            # scalar (e.g. input_representation='returns') never becomes a grid axis and would
            # otherwise never get a column, making it invisible to _write_incremental's header
            # alignment and to rank_stage_b_results' groupby (silent cross-config averaging).
            # Recording every STAGE_B_CONFIG_KEYS constant into every row makes every sweep
            # self-describing regardless of whether a param was varied or held fixed.
            for key in STAGE_B_CONFIG_KEYS:
                if key not in row and key in constant_params:
                    row[key] = constant_params[key]
            row['Seed'] = seed
            row['Repeat'] = r

            model_kwargs = {
                **params,
                **constant_params,
                'verbose': False,
                'n_train_epochs': n_train_epochs,
                'early_stopping_patience': early_stopping_patience,
                'evaluate_hit_rate_upon_training': evaluate_hit_rate,
            }

            t0 = time.perf_counter()
            try:
                temp_model = predictor_class(**model_kwargs)

                # losses (coerce every tensor to float -- loss_*/hit_rate_val/naive_loss_val all
                # return live tensors, which would otherwise poison the frame with object dtype):
                row['Train Loss'] = float(temp_model.loss_train) if evaluate_train_metrics else np.nan
                row['Val Loss'] = float(temp_model.loss_val)
                if evaluate_hit_rate:
                    row['Train HR'] = float(temp_model.hit_rate_train) if evaluate_train_metrics else np.nan
                    row['Val HR'] = float(temp_model.hit_rate_val)

                if record_naive_baseline:
                    naive_val_loss = float(temp_model.naive_loss_val)
                    row['Naive Val Loss'] = naive_val_loss
                    row['Val Loss vs Naive'] = (row['Val Loss'] / naive_val_loss
                                                if naive_val_loss != 0 else np.nan)
                    row['Naive Val HR'] = float(temp_model.naive_hit_rate_val)
                    # drift/collapse diagnostics (agenda 0.2): best constant-direction baseline and
                    # the model's own up-share, both on the final forecast step.
                    row['Always-Up Val HR'] = float(np.mean(temp_model.Y_val[:, -1] > 1.0))
                    row['Pred-Up Share'] = float(np.mean(temp_model.predictions_val[:, -1] > 1.0))

                    if record_direction_diagnostics:
                        # base-rate-insensitive diagnostics + collapse tripwire (§3.2): all computed
                        # from predictions_val/Y_val/X_val already resident in memory above.
                        dir_auc = float(temp_model.dir_auc_val) if not np.isnan(temp_model.dir_auc_val) else np.nan
                        labels_val = temp_model.Y_val[:, -1] > 1.0
                        n_pos, n_neg = int(labels_val.sum()), int((~labels_val).sum())
                        row['Dir AUC'] = dir_auc
                        row['Dir AUC SE'] = evaluation.auc_se(dir_auc, n_pos, n_neg)
                        row['Bal Acc'] = float(temp_model.balanced_accuracy_val) \
                            if not np.isnan(temp_model.balanced_accuracy_val) else np.nan
                        row['Pred Std Ratio'] = float(temp_model.prediction_std_ratio_val)
                        row['Train Prior'] = float(temp_model.train_prior) if temp_model.train_prior is not None else np.nan
                        row['Pos Weight'] = float(temp_model.pos_weight_used) if temp_model.pos_weight_used is not None else np.nan
                        # §4.4 vol-head mechanism read-out (NaN when lambda_vol == 0, i.e. no vol head):
                        vol_corr = temp_model.vol_corr_val
                        row['Vol Corr'] = float(vol_corr) if not np.isnan(vol_corr) else np.nan

                        subgroup = evaluation.subgroup_direction_report(
                            temp_model.direction_scores_val, labels_val, temp_model.X_val, temp_model.Y_val,
                            threshold=temp_model._direction_threshold())
                        for key in DIRECTION_DIAGNOSTIC_SUBGROUP_KEYS:
                            v = subgroup.get(key, np.nan)
                            row[key] = float(v) if not (isinstance(v, float) and np.isnan(v)) else np.nan

                n_val = len(temp_model.X_val)
                if evaluate_hit_rate:
                    hr = row['Val HR']
                    row['Val HR SE'] = float(np.sqrt(hr * (1.0 - hr) / n_val)) if n_val > 0 else np.nan

                row['n Train Samples'] = int(len(temp_model.X_train))
                row['n Val Samples'] = int(n_val)
                row['Val Start'] = str(temp_model.Y_dates_val[0, -1])
                row['Val End'] = str(temp_model.Y_dates_val[-1, -1])
                row['Best Epoch'] = temp_model.best_epoch
                row['Epochs Ran'] = temp_model.n_train_epochs
                row['Runtime s'] = time.perf_counter() - t0
                row['Error'] = ''
            except Exception as e:
                if not catch_errors:
                    raise
                # populate every metric column with NaN so the CSV schema stays stable across rows.
                for col in (['Train Loss', 'Val Loss', 'Train HR', 'Val HR', 'Naive Val Loss',
                            'Val Loss vs Naive', 'Naive Val HR', 'Always-Up Val HR', 'Pred-Up Share',
                            'Val HR SE', 'n Train Samples', 'n Val Samples', 'Val Start', 'Val End',
                            'Best Epoch', 'Epochs Ran',
                            'Dir AUC', 'Dir AUC SE', 'Bal Acc', 'Pred Std Ratio', 'Train Prior', 'Pos Weight',
                            'Vol Corr']
                            + list(DIRECTION_DIAGNOSTIC_SUBGROUP_KEYS)):
                    row.setdefault(col, np.nan)
                row['Runtime s'] = time.perf_counter() - t0
                row['Error'] = repr(e)
                print(f"Config {config_ind + 1}/{n_configs} repeat {r} FAILED: {repr(e)}")

            result_array.append(row)
            _write_incremental(row)

    # convert to frame and sort eventually:
    results = pd.DataFrame(result_array)
    if sort_metric is not None and sort_metric in results.columns:
        minimize = sort_metric in ['Train Loss', 'Val Loss']
        results = results.sort_values(by=sort_metric, ascending=minimize)

    return results


# Stage B category frame: sampling rate (minutes) and the StockPriceDataManager series attribute per
# sampling-rate category. b = hourly (14 rows/trading day), c = daily (14h business day),
# d = weekly (5-day business week).
STAGE_B_CATEGORY_FRAME = {
    #        sampling_rate_minutes, series attribute on StockPriceDataManager
    'b': (60,          'b_interp_prices'),
    'c': (60 * 14,     'c_interp_prices'),
    'd': (60 * 14 * 5, 'd_interp_prices'),
}


def run_stage_b_sweep(category: Literal['b', 'c', 'd'], data_manager: StockPriceDataManager,
                      results_csv_path: Union[Path, str],
                      n_train_epochs: int = 60, early_stopping_patience: int = 10,
                      n_repeats: int = 1, base_seed: int = 0,
                      **grid_and_constants) -> pd.DataFrame:
    """Stage B sweep wrapper: fixes the category frame (sampling rate, prediction hour, series),
    forces hit-rate + naive-baseline recording, and forwards grids/constants to
    predictor_parametrisation_loop. Pass lists to sweep, scalars/tuples as constants.
    Never pass model_save_directory (sweep models are throwaway -- see agenda 2e)."""
    sr, series_attr = STAGE_B_CATEGORY_FRAME[category]
    if 'model_save_directory' in grid_and_constants:
        raise ValueError("Stage B sweep models must not be saved (PredictorManager would rank/deploy them).")
    return predictor_parametrisation_loop(
        LSTMPredictor, evaluate_hit_rate=True, sort_metric='Val HR',
        n_train_epochs=n_train_epochs, early_stopping_patience=early_stopping_patience,
        n_repeats=n_repeats, base_seed=base_seed, results_csv_path=results_csv_path,
        record_naive_baseline=True, catch_errors=True,
        sampling_rate_minutes=sr, daily_prediction_hour=16,
        predict_before_daily_prediction_hour=True,
        price_series=getattr(data_manager, series_attr),
        **grid_and_constants)


# Incumbent (preset) geometries per category -- always carried into the shortlist as reference rows
# (agenda 4.7) so Stage C can answer "did the sweep winner beat the incumbent across folds?".
STAGE_B_INCUMBENTS = {
    'b': {(42, 14): 'b1', (70, 14): 'b2'},
    'c': {(15, 3): 'c1', (40, 5): 'c2'},
    'd': {(16, 2): 'd1', (24, 3): 'd2', (48, 6): 'd3'},
}

# Columns identifying a distinct configuration (everything the Stage C harness needs verbatim, 1.5).
# lambda_cls/class_balanced/dropout/input_representation added for the §7 B1' grid (Stage B's
# retired lambda_dir axis' replacement); harmless for older sweep CSVs that lack these columns --
# rank_stage_b_results only groups by whichever of these are actually present.
STAGE_B_CONFIG_KEYS = ('rolling_window_size', 'forecast_horizon', 'hidden_lstm_layer_size',
                       'n_lstm_layers', 'lambda_dir', 'weight_decay',
                       'lambda_cls', 'class_balanced', 'dropout', 'input_representation',
                       'use_volume_feature', 'lambda_vol')


def rank_stage_b_results(results: Union[pd.DataFrame, Path, str],
                         category: Literal['b', 'c', 'd'] = None,
                         collapse_bounds: Tuple[float, float] = (0.15, 0.85),
                         loss_vs_naive_reliable_max: float = 1.05) -> pd.DataFrame:
    """
    Rank Stage B sweep rows by the §4 criteria (edge over the best constant-direction baseline).

    Encodes the ranking spec, not the human decision: it aggregates repeats, computes the primary
    metric ``HR edge = Val HR - max(Always-Up Val HR, 1 - Always-Up Val HR)``, applies the SE-aware
    significance gate, and attaches the collapse / convergence / magnitude diagnostic flags. The
    returned frame is the raw material for the human-edited STAGE_B_SHORTLIST.md.

    Parameters
    ----------
    results : DataFrame or path
        A sweep result frame or a CSV written by predictor_parametrisation_loop. Multiple sweep
        CSVs can be concatenated (pd.concat) before passing in.
    category : {'b','c','d'}, optional
        If given, incumbent geometries are flagged in an ``is_incumbent`` / ``incumbent`` column.
    collapse_bounds : (float, float)
        Pred-Up Share outside this range -> 'direction-collapsed' (shortlist-ineligible, §4.4).
    loss_vs_naive_reliable_max : float
        Val Loss vs Naive above this on an edge-winner -> 'magnitude-unreliable' note (§4.3).

    Returns
    -------
    DataFrame sorted by HR edge (desc). One row per distinct configuration (repeats aggregated),
    with columns: the STAGE_B_CONFIG_KEYS present in the input, n_repeats, Val HR mean/std, Val HR
    SE (repeat-adjusted), HR edge, eligibility ('strong'/'eligible'/'below-SE'), Always-Up Val HR,
    Val Loss vs Naive, Pred-Up Share, Best Epoch, flags, is_incumbent.
    """
    if not isinstance(results, pd.DataFrame):
        results_path = Path(results)
        df = pd.read_csv(results_path)
        # inject constant config-keys from the sidecar so the ranked frame is self-complete for the
        # §5 shortlist / Stage C handoff (constants aren't recorded as CSV columns -- only swept axes
        # are -- so e.g. a constant forecast_horizon would otherwise be missing and break incumbent
        # (RW, FH) matching and the shortlist's Stage-C constructor kwargs):
        sidecar = results_path.with_suffix('.constants.json')
        if sidecar.exists():
            try:
                consts = json.loads(sidecar.read_text()).get('_constants', {})
                for key in STAGE_B_CONFIG_KEYS:
                    if key not in df.columns and key in consts and not isinstance(consts[key], str):
                        df[key] = consts[key]
            except (ValueError, OSError):
                pass
    else:
        df = results.copy()

    # drop error rows (they have no metrics to rank):
    if 'Error' in df.columns:
        err = df['Error'].astype(str).str.strip()
        df = df[(err == '') | (err.str.lower() == 'nan')].copy()
    # quarantine short/malformed rows (e.g. a column-shifted append from a pre-b959b6a CSV):
    # a genuine row always has a recorded runtime, so this is a cheap, general corruption filter
    # independent of the Error-column check above.
    if 'Runtime s' in df.columns:
        df = df[df['Runtime s'].notna()].copy()
    df = df[df['Val HR'].notna()].copy()
    if df.empty:
        return pd.DataFrame()

    group_cols = [c for c in STAGE_B_CONFIG_KEYS if c in df.columns]

    def _agg(g):
        n = len(g)
        vhr = g['Val HR'].astype(float)
        au = g['Always-Up Val HR'].astype(float).mean() if 'Always-Up Val HR' in g else np.nan
        # per-config binomial SE averaged then reduced by sqrt(n_repeats) (agenda 4.2):
        base_se = g['Val HR SE'].astype(float).mean() if 'Val HR SE' in g else np.nan
        eff_se = base_se / np.sqrt(n) if not np.isnan(base_se) else np.nan
        # same repeat-reduction logic for Dir AUC (§3.3, B1' primary ranking metric, §7):
        dauc = g['Dir AUC'].astype(float).mean() if 'Dir AUC' in g else np.nan
        base_dauc_se = g['Dir AUC SE'].astype(float).mean() if 'Dir AUC SE' in g else np.nan
        eff_dauc_se = base_dauc_se / np.sqrt(n) if not np.isnan(base_dauc_se) else np.nan
        out = {
            'n_repeats': n,
            'Val HR': vhr.mean(),
            'Val HR std': vhr.std(ddof=0) if n > 1 else 0.0,
            'Val HR SE': eff_se,
            'Always-Up Val HR': au,
            'Val Loss vs Naive': g['Val Loss vs Naive'].astype(float).mean() if 'Val Loss vs Naive' in g else np.nan,
            'Pred-Up Share': g['Pred-Up Share'].astype(float).mean() if 'Pred-Up Share' in g else np.nan,
            'Best Epoch': g['Best Epoch'].astype(float).mean() if 'Best Epoch' in g else np.nan,
            'Dir AUC': dauc,
            'Dir AUC SE': eff_dauc_se,
            'Pred Std Ratio': g['Pred Std Ratio'].astype(float).mean() if 'Pred Std Ratio' in g else np.nan,
        }
        return pd.Series(out)

    agg = (df.groupby(group_cols, dropna=False).apply(_agg).reset_index()
           if group_cols else _agg(df).to_frame().T)

    # primary metric: edge over the best constant-direction predictor on that val block (§4.1):
    best_constant = np.maximum(agg['Always-Up Val HR'], 1.0 - agg['Always-Up Val HR'])
    agg['HR edge'] = agg['Val HR'] - best_constant

    # SE-aware significance gate (§4.2), extended per §3.3 / §7: a config qualifies via EITHER the
    # legacy HR-edge gate OR the Dir AUC edge gate (Dir AUC - 0.5); the stronger of the two wins and
    # which metric passed is recorded (ties prefer HR, for continuity with Stage B's original metric):
    def _gate_level(edge, se):
        if se is None or np.isnan(se) or se == 0 or edge is None or np.isnan(edge):
            return None
        if edge >= 2 * se:
            return 'strong'
        if edge >= 1 * se:
            return 'eligible'
        return 'below-SE'

    def _sig(row):
        hr_level = _gate_level(row.get('HR edge'), row.get('Val HR SE'))
        dir_auc = row.get('Dir AUC', np.nan)
        auc_edge = (dir_auc - 0.5) if not (dir_auc is None or np.isnan(dir_auc)) else np.nan
        auc_level = _gate_level(auc_edge, row.get('Dir AUC SE'))
        rank = {'strong': 2, 'eligible': 1, 'below-SE': 0}
        candidates = [(lvl, via) for lvl, via in ((hr_level, 'HR'), (auc_level, 'AUC')) if lvl is not None]
        if not candidates:
            return 'n/a'
        best_level, best_via = max(candidates, key=lambda t: (rank[t[0]], t[1] == 'HR'))
        return f"{best_level} (via {best_via})"
    agg['significance'] = agg.apply(_sig, axis=1)

    # diagnostic flags (§4.3-4.5, extended by §3.3's collapse tripwire):
    def _flags(row):
        flags = []
        pu = row['Pred-Up Share']
        if not np.isnan(pu) and (pu < collapse_bounds[0] or pu > collapse_bounds[1]):
            flags.append('direction-collapsed')      # shortlist-ineligible (§4.4)
        psr = row.get('Pred Std Ratio', np.nan)
        if not np.isnan(psr) and psr < 0.1:
            # F1 collapse tripwire: subsumes and is stricter than the Pred-Up Share bounds check above
            # (a constant emitter can sit at Pred-Up Share 1.0 OR land near 0.5 by chance of which
            # constant it emits -- this catches both):
            flags.append('collapsed-output')
        be = row['Best Epoch']
        if not np.isnan(be) and be <= 2:
            flags.append('best-epoch<=2')             # barely trained, near-init noise (§4.5)
        lvn = row['Val Loss vs Naive']
        if row['HR edge'] > 0 and not np.isnan(lvn) and lvn > loss_vs_naive_reliable_max:
            flags.append('magnitude-unreliable')      # direction may be usable, magnitudes not (§4.3)
        return ', '.join(flags)
    agg['flags'] = agg.apply(_flags, axis=1)

    # shortlist eligibility: significance gate passed (either metric) AND not collapsed (§4.2, 4.4, §3.3):
    agg['shortlist_eligible'] = agg.apply(
        lambda r: str(r['significance']).startswith(('eligible', 'strong'))
                  and 'direction-collapsed' not in r['flags']
                  and 'collapsed-output' not in r['flags'],
        axis=1)

    # incumbent tagging (§4.7):
    if category is not None and 'rolling_window_size' in agg.columns and 'forecast_horizon' in agg.columns:
        inc = STAGE_B_INCUMBENTS.get(category, {})
        agg['incumbent'] = agg.apply(
            lambda r: inc.get((int(r['rolling_window_size']), int(r['forecast_horizon'])), ''), axis=1)
        agg['is_incumbent'] = agg['incumbent'] != ''
    else:
        agg['incumbent'] = ''
        agg['is_incumbent'] = False

    return agg.sort_values('HR edge', ascending=False).reset_index(drop=True)


def stage_b_shortlist_markdown(ranked: pd.DataFrame, category: str, top_k: int = 5,
                               lambda_star=None, weight_decay_star=None, notes: str = '',
                               source_csv: str = '') -> str:
    """
    Render one category's §5 shortlist table from a rank_stage_b_results() frame.

    Produces the top_k eligible configurations PLUS every incumbent reference row (§4.7), in the
    exact §5 column layout. This is a starting point for the human-edited STAGE_B_SHORTLIST.md --
    it is NOT auto-committed and does not itself decide anything (agenda 5.2).
    """
    def _fmt(v, nd=3):
        return '' if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{nd}f}"

    eligible = ranked[ranked.get('shortlist_eligible', False)].head(top_k)
    incumbents = ranked[ranked.get('is_incumbent', False)]
    shown = pd.concat([eligible, incumbents]).drop_duplicates(
        subset=[c for c in STAGE_B_CONFIG_KEYS if c in ranked.columns])

    lines = [f"### Category {category}", '']
    if lambda_star is not None or weight_decay_star is not None:
        lines.append(f"**B1 loss choice:** lambda_dir* = {lambda_star}, weight_decay* = {weight_decay_star}. {notes}")
        lines.append('')
    lines.append("| rank | RW | FH | hidden | layers | lambda_dir | wd | Val HR (+-SE) | HR edge | "
                 "Loss vs Naive | Pred-Up | Best Epoch | flags | ref |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for rank, (_, r) in enumerate(shown.iterrows(), 1):
        ref = r.get('incumbent', '') or ('incumbent' if r.get('is_incumbent') else '')
        lines.append(
            f"| {rank} | {r.get('rolling_window_size','')} | {r.get('forecast_horizon','')} | "
            f"{r.get('hidden_lstm_layer_size','')} | {r.get('n_lstm_layers','')} | "
            f"{r.get('lambda_dir','')} | {r.get('weight_decay','')} | "
            f"{_fmt(r['Val HR'])} +- {_fmt(r.get('Val HR SE'))} | {_fmt(r['HR edge'])} | "
            f"{_fmt(r.get('Val Loss vs Naive'))} | {_fmt(r.get('Pred-Up Share'),2)} | "
            f"{_fmt(r.get('Best Epoch'),1)} | {r.get('flags','')} | {ref} |")
    if source_csv:
        lines += ['', f"Source CSV: `{source_csv}`"]
    return '\n'.join(lines)