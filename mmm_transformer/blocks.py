"""Multi-input transformer blocks for the Causal Transformer MMM.

Implements the stacked B-block architecture from Melnychuk et al. (2022),
adapted for three MMM streams:
  A  — treatment stream  (media spend per channel)
  X  — covariate stream  (control variables)
  Y  — outcome stream    (past sales / KPIs)

Each MultiInputBlock:
  1. Causal self-attention within each stream (with shared relative PE)
  2. Two cross-attentions per stream, attending to the other two streams
     (causal mask applied; static covariate V added to the pooled cross-attn output)
  3. Feed-forward layer
  All with residual connections and LayerNorm.

The cross-attention pattern:
  A attends to X and Y  →  captures how covariate/outcome history informs treatment dynamics
  X attends to A and Y  →  captures how spend and outcomes inform control variable context
  Y attends to A and X  →  captures how spend and controls drive outcome dynamics

The static covariate V is added to the cross-attention output of each stream (per CT paper):
  "We add the representation vector of static covariates Ṽ when pooling different
   cross-attention outputs."
"""

from typing import Optional

import torch
import torch.nn as nn

from .config import MMMConfig
from .attention import MaskedMultiHeadAttention, RelativePositionalEncoding


class FeedForward(nn.Module):
    """Position-wise feed-forward network (ReLU, as in CT paper)."""

    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class StreamLayer(nn.Module):
    """Processing for one stream inside a multi-input block.

    Order of operations (Pre-LN variant for training stability):
      norm → self-attn  → residual
      norm → cross-attn₁ + cross-attn₂ (+ V) → residual
      norm → feed-forward → residual

    Static covariate V (shape [B, d_model]) is broadcast over the time axis and
    added to the pooled cross-attention output, as described in the CT paper.
    """

    def __init__(self, config: MMMConfig, rel_pe: RelativePositionalEncoding):
        super().__init__()
        d = config.d_model
        # Self-attention with shared relative PE (causal, temporal)
        self.self_attn = MaskedMultiHeadAttention(d, config.n_heads, config.dropout, rel_pe)
        # Cross-attentions to the two other streams (no relative PE across streams)
        self.cross_attn_1 = MaskedMultiHeadAttention(d, config.n_heads, config.dropout)
        self.cross_attn_2 = MaskedMultiHeadAttention(d, config.n_heads, config.dropout)
        self.ff = FeedForward(d, config.d_ff, config.dropout)

        # Pre-LN: normalise before each sub-layer
        self.norm_self = nn.LayerNorm(d)
        self.norm_cross = nn.LayerNorm(d)
        self.norm_ff = nn.LayerNorm(d)

    def forward(
        self,
        x: torch.Tensor,                    # [B, T, d]  this stream
        other1: torch.Tensor,               # [B, T, d]  other stream 1
        other2: torch.Tensor,               # [B, T, d]  other stream 2
        V: Optional[torch.Tensor],          # [B, d]     static covariates (or None)
        mask: torch.Tensor,                 # [T, T]     causal mask (True = mask out)
    ) -> torch.Tensor:                      # [B, T, d]
        # 1. Causal self-attention within this stream
        x = x + self.self_attn(self.norm_self(x), self.norm_self(x), self.norm_self(x), mask)

        # 2. Cross-attention to the other two streams (average their outputs)
        xn = self.norm_cross(x)
        ca = (
            self.cross_attn_1(xn, other1, other1, mask) +
            self.cross_attn_2(xn, other2, other2, mask)
        ) / 2.0

        # Add static covariate contribution (broadcast over time axis)
        if V is not None:
            ca = ca + V.unsqueeze(1)        # [B, 1, d] → broadcast to [B, T, d]

        x = x + ca

        # 3. Feed-forward
        x = x + self.ff(self.norm_ff(x))
        return x


class MultiInputBlock(nn.Module):
    """One of B stacked multi-input transformer blocks (Fig. 1 of CT paper).

    Processes all three streams simultaneously, with bidirectional cross-attention
    between them and shared static covariate injection.
    """

    def __init__(self, config: MMMConfig, rel_pe: RelativePositionalEncoding):
        super().__init__()
        # Each stream has its own StreamLayer with independent weight matrices
        # but the same shared relative PE
        self.stream_A = StreamLayer(config, rel_pe)   # treatment
        self.stream_X = StreamLayer(config, rel_pe)   # covariates
        self.stream_Y = StreamLayer(config, rel_pe)   # outcomes

    def forward(
        self,
        A: torch.Tensor,                    # [B, T, d]  treatment stream
        X: torch.Tensor,                    # [B, T, d]  covariate stream
        Y: torch.Tensor,                    # [B, T, d]  outcome stream
        V: Optional[torch.Tensor],          # [B, d]     static covariates
        mask: torch.Tensor,                 # [T, T]     causal mask
    ):
        # All three streams updated simultaneously using outputs of the *current* block
        # (parallel update, as in the CT paper figure)
        A_new = self.stream_A(A, X, Y, V, mask)
        X_new = self.stream_X(X, A, Y, V, mask)
        Y_new = self.stream_Y(Y, A, X, V, mask)
        return A_new, X_new, Y_new
