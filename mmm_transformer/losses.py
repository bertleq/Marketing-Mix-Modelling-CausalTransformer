"""Loss functions for the Causal Transformer MMM.

Three components:

1. factual_outcome_loss (L_GY)
   Standard MSE between predicted outcome at t and actual outcome at t+1.
   Corresponds to Eq. 15 in the CT paper.

2. cdc_loss_continuous (L_GA + L_conf)
   Continuous-spend adaptation of the Counterfactual Domain Confusion loss
   (CDC, Eq. 16-18 in CT paper).

   In the original CT the treatment is categorical (apply/don't apply) and
   the CDC loss minimises the cross-entropy between GA(Φ_t) and a *uniform*
   distribution over treatments.  Here spend is continuous, so we adapt:

     L_GA   = MSE( GA(Φ_t), a_normalised )       [GA learns to predict spend]
     L_conf = MSE( GA(Φ_t), 0.5 )                [Φ_t pushed to predict constant → confused]

   Interpretation:
     - L_GA  trains GA to extract spend from Φ_t  (analogous to cross-entropy vs actual A_t)
     - L_conf trains Φ_t to output 0.5 for all channels, i.e. "I don't know the spend level"
              (analogous to cross-entropy vs uniform distribution in the categorical case)
   These two objectives are applied to separate parameter groups in the trainer:
     - L_GA  → optimise θ_A (GA parameters) only
     - L_conf → optimise θ_R (representation / encoder parameters) only

3. MAPPriorLoss
   Optional MAP prior on the causal effects of each channel.

   Two modes, combinable per channel:

   a) Sign prior (gradient-based, no extra forward pass):
      Computes ∂ŷ_mean / ∂a_k via autograd (marginal effect of channel k).
      Penalises the wrong sign via a hinge loss:
        L_sign_k = ReLU( −sign_k × ∂ŷ / ∂a_k )

   b) Gaussian ROI prior (applied when ATE_k is available, computed every N steps
      by the trainer):
        L_roi_k = ( ATE_k − μ_k )² / ( 2 σ_k² )
      This corresponds to −log N( ATE_k | μ_k, σ_k ), the Gaussian MAP term.
"""

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import MMMConfig


# ── 1. Factual outcome loss ───────────────────────────────────────────────────

def factual_outcome_loss(
    y_pred: torch.Tensor,                       # [B, T, n_y]
    y_true: torch.Tensor,                       # [B, T, n_y]
    valid_mask: Optional[torch.Tensor] = None,  # [B, T] bool, True = valid
) -> torch.Tensor:
    """MSE on one-step-ahead outcome prediction (Eq. 15 in CT paper).

    At time t the representation Φ_t is used to predict Y_{t+1}.
    We implement this by shifting: compare y_pred[:, :-1] with y_true[:, 1:].
    """
    pred = y_pred[:, :-1]   # [B, T-1, n_y]
    true = y_true[:, 1:]    # [B, T-1, n_y]

    loss = F.mse_loss(pred, true, reduction='none')   # [B, T-1, n_y]

    if valid_mask is not None:
        mask = valid_mask[:, 1:].unsqueeze(-1).float()  # [B, T-1, 1]
        loss = (loss * mask).sum() / mask.sum().clamp(min=1.0)
    else:
        loss = loss.mean()

    return loss


# ── 2. Continuous CDC loss ────────────────────────────────────────────────────

def cdc_loss_continuous(
    a_pred: torch.Tensor,   # [B, T, K]  GA(Φ_t), predicted spend ∈ [0, 1]
    a_true: torch.Tensor,   # [B, T, K]  normalised actual spend ∈ [0, 1]
    alpha: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """Continuous-spend CDC loss (Eq. 16-18 adapted from CT paper).

    Returns a dict with two loss terms so the trainer can route gradients
    to the correct parameter groups:
        'L_GA'   — for θ_A only  (G_A learns to predict spend from Φ_t)
        'L_conf' — for θ_R only  (Φ_t pushed to predict mean → spend-invariant)
    """
    # GA learns spend prediction (drives θ_A)
    L_GA = F.mse_loss(a_pred, a_true)

    # Confusion: force GA output toward constant 0.5 (drives θ_R adversarially)
    # 0.5 is the midpoint of [0,1] — the "uniform / no-information" prediction
    L_conf = alpha * F.mse_loss(a_pred, torch.full_like(a_pred, 0.5))

    return {'L_GA': L_GA, 'L_conf': L_conf}


# ── 3. MAP prior loss ─────────────────────────────────────────────────────────

class MAPPriorLoss(nn.Module):
    """Optional MAP prior on channel-level causal effects.

    Prior A — sign prior (gradient-based, cheap):
        For each channel k with a sign prior s_k ∈ {+1, −1}:
          L_sign_k = ReLU( −s_k × mean_t,b[ ∂ŷ / ∂a_k ] )
        This penalises cases where the average marginal effect has the wrong sign.
        Implemented via autograd; no extra forward pass required.

    Prior B — Gaussian ROI prior (batch-ATE-based):
        For each channel k with prior (μ_k, σ_k):
          L_roi_k = ( ATE_k − μ_k )² / ( 2 σ_k² )
        ATE_k is passed in from the trainer (computed every N steps).

    Both priors are scaled by config.map_prior_weight in the trainer.
    """

    def __init__(self, config: MMMConfig):
        super().__init__()
        K = config.n_channels

        sign = config.channel_ate_sign_prior or ([0] * K)
        self.register_buffer('sign_prior', torch.tensor(sign, dtype=torch.float))  # [K]

        self.has_roi_prior = (
            config.channel_roi_prior_mean is not None
            and config.channel_roi_prior_std is not None
        )
        if self.has_roi_prior:
            self.register_buffer(
                'roi_mean', torch.tensor(config.channel_roi_prior_mean, dtype=torch.float))
            self.register_buffer(
                'roi_std',  torch.tensor(config.channel_roi_prior_std,  dtype=torch.float))

    def sign_loss(
        self,
        y_pred: torch.Tensor,   # [B, T, n_y]  — must have requires_grad=True path
        spend: torch.Tensor,    # [B, T, K]    — must have requires_grad=True
    ) -> torch.Tensor:
        """Hinge penalty when the marginal effect has the wrong sign.

        Computes ∂(mean ŷ)/∂a_k for every channel k via a single autograd call,
        then applies a hinge loss for channels with a non-zero sign prior.
        """
        active = self.sign_prior.abs() > 0                          # [K]
        if not active.any():
            return spend.new_zeros(1)

        # Scalar backward target: mean predicted outcome
        y_scalar = y_pred.mean()
        grads = torch.autograd.grad(
            y_scalar, spend,
            create_graph=True,
            retain_graph=True,
        )[0]                                                         # [B, T, K]

        mean_grad = grads.mean(dim=(0, 1))                          # [K]

        # Hinge: 0 when sign is correct, positive when wrong
        hinge = F.relu(-self.sign_prior * mean_grad)                # [K]
        return (hinge * active.float()).mean()

    def gaussian_roi_loss(self, ate_per_channel: torch.Tensor) -> torch.Tensor:
        """Gaussian log-prior on per-channel ATE.

        ate_per_channel: [K]  — mean ATE over batch and time steps
        """
        if not self.has_roi_prior:
            return ate_per_channel.new_zeros(1)

        nll = 0.5 * ((ate_per_channel - self.roi_mean) / self.roi_std.clamp(min=1e-8)) ** 2
        return nll.mean()
