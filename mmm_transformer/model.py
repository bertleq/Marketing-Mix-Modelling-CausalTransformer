"""CausalTransformerMMM — main model.

Adapts the Causal Transformer (Melnychuk et al., ICML 2022) to Media Mix Modeling.

Mapping from healthcare to MMM:
  A_t  (treatments)         ←  media spend per channel at time t
  X_t  (time-varying cov.)  ←  control variables (price, seasonality, temperature …)
  Y_t  (outcomes)           ←  sales / revenue / conversions
  V    (static covariates)  ←  brand / market features fixed over time

Key differences from the original CT:
  1. Treatment stream uses *channel tokens* (one per channel) built from Fourier-encoded
     spend + learned channel embedding + projected creative embeddings.
     Channel-level self-attention captures cross-channel spend interactions before
     mean-pooling into the single temporal treatment stream.
  2. CDC loss is adapted for continuous spend (regression-based domain confusion).
  3. GY receives both Φ_t and the raw normalised spend, enabling direct causal
     intervention at inference time by swapping the spend tensor.

Forward pass returns:
  y_pred  [B, T, n_y]    — predicted outcome at t (targets t+1 via shifted loss)
  a_pred  [B, T, K]      — spend predicted from Φ_t (used in CDC loss)
  repr    [B, T, d_repr] — balanced representations Φ
"""

from typing import Dict, Optional

import torch
import torch.nn as nn

from .config import MMMConfig
from .encoders import ChannelTokenizer, ChannelAttention
from .attention import RelativePositionalEncoding
from .blocks import MultiInputBlock


class CausalTransformerMMM(nn.Module):

    def __init__(self, config: MMMConfig):
        super().__init__()
        self.config = config
        d = config.d_model

        # ── Treatment stream encoder ──────────────────────────────────────────
        # spend [B,T,K] + creatives [K,D] → channel tokens [B,T,K,d] →
        # channel attention [B,T,K,d] → mean pool [B,T,d] → treatment stream
        self.channel_tokenizer = ChannelTokenizer(config)
        self.channel_attention = ChannelAttention(config)
        self.treatment_proj = nn.Sequential(
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )

        # ── Covariate stream encoder ──────────────────────────────────────────
        self.covariate_proj = nn.Sequential(
            nn.Linear(config.n_controls, d),
            nn.LayerNorm(d),
        )

        # ── Outcome stream encoder ────────────────────────────────────────────
        # Fed with *past* outcomes; at inference, autoregressive roll-out
        self.outcome_proj = nn.Sequential(
            nn.Linear(config.n_outcomes, d),
            nn.LayerNorm(d),
        )

        # ── Static covariate encoder ──────────────────────────────────────────
        self.has_static = config.n_static > 0
        if self.has_static:
            self.static_proj = nn.Sequential(
                nn.Linear(config.n_static, d),
                nn.GELU(),
                nn.Linear(d, d),
                nn.LayerNorm(d),
            )

        # ── Shared relative PE (all heads, all blocks, all streams) ───────────
        d_qkv = d // config.n_heads
        self.rel_pe = RelativePositionalEncoding(d_qkv, config.lmax)

        # ── B stacked multi-input transformer blocks ──────────────────────────
        self.blocks = nn.ModuleList([
            MultiInputBlock(config, self.rel_pe)
            for _ in range(config.n_blocks)
        ])

        # ── Balanced representation (Eq. 10, CT paper) ───────────────────────
        # Φ_t = ELU(Linear(mean(A^B_t, X^B_t, Y^B_t)))
        self.repr_proj = nn.Sequential(
            nn.Linear(d, config.d_repr),
            nn.Dropout(config.dropout),
            nn.ELU(),
        )

        # ── GY: outcome prediction head ───────────────────────────────────────
        # Receives Φ_t (treatment-invariant) + raw normalised spend at time t.
        # The raw spend is passed separately so that counterfactual ATEs can be
        # computed by swapping spend without re-running the whole transformer.
        self.G_Y = nn.Sequential(
            nn.Linear(config.d_repr + config.n_channels, config.n_fc),
            nn.ELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.n_fc, config.n_outcomes),
        )

        # ── GA: treatment predictor (adversarial head) ────────────────────────
        # Predicts normalised spend per channel from Φ_t.
        # Used in the CDC loss to push Φ_t to be non-predictive of spend.
        self.G_A = nn.Sequential(
            nn.Linear(config.d_repr, config.n_fc),
            nn.ELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.n_fc, config.n_channels),
            nn.Sigmoid(),   # outputs ∈ [0, 1] matching normalised spend target
        )

        # Pre-allocate causal mask for max_seq_len (upper-triangular, True = mask future)
        T = config.max_seq_len
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
        self.register_buffer('_causal_mask', causal)

        self._init_weights()

    # ── Weight initialisation ─────────────────────────────────────────────────

    def _init_weights(self):
        for name, p in self.named_parameters():
            if p.dim() >= 2 and 'weight' in name:
                nn.init.xavier_uniform_(p)
            elif 'bias' in name:
                nn.init.zeros_(p)
        # Keep PE init (already done in RelativePositionalEncoding)

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _get_mask(self, T: int) -> torch.Tensor:
        """Causal mask of shape [T, T] for the current sequence length."""
        return self._causal_mask[:T, :T]

    def _encode_treatment(
        self,
        spend: torch.Tensor,                        # [B, T, K]
        text_emb: Optional[torch.Tensor],           # [K, D_text]
        img_emb: Optional[torch.Tensor],            # [K, D_img]
    ) -> torch.Tensor:                              # [B, T, d_model]
        tokens = self.channel_tokenizer(spend, text_emb, img_emb)  # [B, T, K, d]
        tokens = self.channel_attention(tokens)                      # [B, T, K, d]
        stream = tokens.mean(dim=2)                                  # [B, T, d]  mean pool over K
        return self.treatment_proj(stream)

    # ── Forward pass ──────────────────────────────────────────────────────────

    def forward(
        self,
        spend: torch.Tensor,                        # [B, T, K]  normalised ∈ [0, 1]
        controls: torch.Tensor,                     # [B, T, C]
        outcomes: torch.Tensor,                     # [B, T, n_y]  past observed outcomes
        static: Optional[torch.Tensor] = None,      # [B, S]
        text_emb: Optional[torch.Tensor] = None,    # [K, D_text]
        img_emb: Optional[torch.Tensor] = None,     # [K, D_img]
    ) -> Dict[str, torch.Tensor]:
        """
        Returns:
            y_pred  [B, T, n_y]    predicted outcome (targets t+1, evaluated with shifted MSE)
            a_pred  [B, T, K]      spend reconstructed from Φ (for CDC adversarial loss)
            repr    [B, T, d_repr] balanced representations Φ
        """
        T = spend.shape[1]
        mask = self._get_mask(T)

        # Encode the three input streams to d_model
        A = self._encode_treatment(spend, text_emb, img_emb)   # [B, T, d]
        X = self.covariate_proj(controls)                       # [B, T, d]
        Y = self.outcome_proj(outcomes)                         # [B, T, d]

        # Static covariate vector (added to cross-attention pooling inside each block)
        V: Optional[torch.Tensor] = None
        if self.has_static and static is not None:
            V = self.static_proj(static)                        # [B, d]

        # B stacked multi-input transformer blocks
        for block in self.blocks:
            A, X, Y = block(A, X, Y, V, mask)

        # Balanced representation: Φ_t = ELU(Linear( (A^B + X^B + Y^B) / 3 ))
        Phi = self.repr_proj((A + X + Y) / 3.0)                # [B, T, d_repr]

        # GY: predict next outcome — Φ_t (confounding-free) + current spend (causal signal)
        y_pred = self.G_Y(torch.cat([Phi, spend], dim=-1))     # [B, T, n_y]

        # GA: predict normalised spend from Φ_t (adversarial, CDC loss)
        a_pred = self.G_A(Phi)                                  # [B, T, K]

        return {'y_pred': y_pred, 'a_pred': a_pred, 'repr': Phi}

    # ── Convenience: single market, no batch dim ──────────────────────────────

    def predict(
        self,
        spend: torch.Tensor,                        # [T, K]
        controls: torch.Tensor,                     # [T, C]
        outcomes: torch.Tensor,                     # [T, n_y]
        static: Optional[torch.Tensor] = None,      # [S]
        text_emb: Optional[torch.Tensor] = None,
        img_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:                              # [T, n_y]
        """Single-market inference (adds/removes batch dim automatically)."""
        self.eval()
        with torch.no_grad():
            out = self.forward(
                spend.unsqueeze(0),
                controls.unsqueeze(0),
                outcomes.unsqueeze(0),
                static.unsqueeze(0) if static is not None else None,
                text_emb, img_emb,
            )
        return out['y_pred'].squeeze(0)
