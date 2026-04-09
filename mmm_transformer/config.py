"""Configuration dataclass for the Causal Transformer MMM."""

from dataclasses import dataclass, field
from typing import Optional, List


@dataclass
class MMMConfig:
    # ── Data dimensions ──────────────────────────────────────────────────────
    n_channels: int = 20          # K: media/creative channels
    n_controls: int = 8           # C: time-varying control variables (price, seasonality, …)
    n_outcomes: int = 1           # n_y: target variables (sales, conversions, …)
    n_static: int = 0             # S: static market/brand features (0 = not used)

    # Creative embeddings — pre-computed offline (e.g. CLIP/BERT), per channel, static over time
    text_emb_dim: int = 0         # D_text; 0 = not used
    image_emb_dim: int = 0        # D_img;  0 = not used
    creative_proj_dim: int = 64   # intermediate projection dim before d_model

    # ── Transformer architecture (follows CT paper) ───────────────────────────
    d_model: int = 128            # dh: hidden dim shared across all three streams
    n_heads: int = 4              # attention heads (d_model must be divisible)
    n_blocks: int = 3             # B: stacked multi-input transformer blocks
    d_ff: int = 256               # feed-forward inner dim (typically 2 × d_model)
    d_repr: int = 64              # dr: balanced representation dim (output of repr_proj)
    n_fc: int = 128               # hidden units in GY and GA prediction heads

    # Fourier encoding for continuous spend values (per channel token)
    # Maps a scalar spend ∈ [0,1] → sin/cos features at log-spaced frequencies
    n_fourier_freqs: int = 16     # number of frequency bands
    max_log_freq: float = 4.0     # frequencies span [2^0, 2^max_log_freq]

    # Relative positional encoding (Shaw et al. 2018) — shared across all heads and blocks
    lmax: int = 13                # max distinguishable temporal distance (weeks)

    # Channel self-attention (across K channels within each time step, no causal mask)
    n_channel_heads: int = 4      # heads for cross-channel attention

    # ── Training ─────────────────────────────────────────────────────────────
    dropout: float = 0.1
    alpha: float = 1.0            # weight of CDC confusion loss (Eq. 18 in CT paper)
    ema_beta: float = 0.999       # EMA smoothing factor for adversarial stability
    lr: float = 3e-4
    weight_decay: float = 1e-4
    batch_size: int = 8           # N markets per batch
    max_seq_len: int = 156        # 3 years × 52 weeks
    grad_clip: float = 1.0

    # ── MAP prior (optional) ──────────────────────────────────────────────────
    # Gradient-based sign prior: penalises wrong-sign marginal effects via autograd,
    # no extra forward pass needed.
    # Optional Gaussian prior on per-channel ATEs computed every N steps.
    use_map_prior: bool = False
    map_prior_weight: float = 0.1
    map_prior_every_n_steps: int = 10

    # Per-channel ATE sign prior: +1 (positive effect), -1 (negative), 0 (skip)
    # Length must equal n_channels when provided.
    channel_ate_sign_prior: Optional[List[int]] = None

    # Per-channel Gaussian prior on ROI.  Both lists must be length n_channels.
    channel_roi_prior_mean: Optional[List[float]] = None
    channel_roi_prior_std: Optional[List[float]] = None

    def __post_init__(self):
        assert self.d_model % self.n_heads == 0, (
            f"d_model={self.d_model} must be divisible by n_heads={self.n_heads}"
        )
        assert self.d_model % self.n_channel_heads == 0, (
            f"d_model={self.d_model} must be divisible by n_channel_heads={self.n_channel_heads}"
        )
        if self.channel_ate_sign_prior is not None:
            assert len(self.channel_ate_sign_prior) == self.n_channels
        if self.channel_roi_prior_mean is not None:
            assert len(self.channel_roi_prior_mean) == self.n_channels
        if self.channel_roi_prior_std is not None:
            assert len(self.channel_roi_prior_std) == self.n_channels
