"""Multi-head attention with shared relative positional encoding.

Implements the attention mechanism from the Causal Transformer (CT) paper
(Melnychuk et al., ICML 2022), specifically:

  - Shared trainable relative PE (Shaw et al., 2018) across all heads and blocks
  - Modified attention scores:  α_ij = softmax_j( (Q_i·(K_j + a^K_ij)) / √d )
  - Modified attention output:  o_i  = Σ_j α_ij (V_j + a^V_ij)
  - Causal mask: future positions set to −∞
  - Attentional dropout on attention weights

Key simplification from CT paper: no final output projection after head concatenation
(reduces risk of overfitting on limited MMM data).

Relative PE encodes *distance* between positions, not absolute position, which is
more robust to varying sequence lengths and ensures that only relative order of
spend/outcomes matters, not the absolute week number.
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RelativePositionalEncoding(nn.Module):
    """Trainable relative positional encoding (Shaw et al., 2018).

    Stores weight vectors w^K and w^V for distances d ∈ {0, 1, …, lmax}.
    Distance is clipped: d = clip(i - j, 0, lmax) for causal (i ≥ j) attention.

    For future positions (j > i), the causal mask sets the logit to −∞, so
    the relative PE values there are never used.

    Shared across all attention heads and all transformer blocks (as in CT paper).
    Total parameters: 2 × (lmax + 1) × d_qkv.
    """

    def __init__(self, d_qkv: int, lmax: int):
        super().__init__()
        self.lmax = lmax
        self.d_qkv = d_qkv
        # d=0: attending to self; d=lmax: attending to position ≥ lmax steps back
        self.w_k = nn.Parameter(torch.empty(lmax + 1, d_qkv))
        self.w_v = nn.Parameter(torch.empty(lmax + 1, d_qkv))
        nn.init.normal_(self.w_k, std=0.02)
        nn.init.normal_(self.w_v, std=0.02)

    @torch.no_grad()
    def _distance_matrix(self, T: int, device: torch.device) -> torch.Tensor:
        """d[i, j] = clip(i - j, 0, lmax).  Shape [T, T]."""
        i = torch.arange(T, device=device).unsqueeze(1)   # [T, 1]
        j = torch.arange(T, device=device).unsqueeze(0)   # [1, T]
        return torch.clamp(i - j, 0, self.lmax)           # [T, T]

    def get_biases(
        self,
        Q: torch.Tensor,   # [B, H, T, d_qkv]
        T: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute the relative PE bias terms for scores and values.

        Returns:
            rel_score_bias: [B, H, T, T]   — added to scaled dot-product scores
            a_v:            [T, T, d_qkv]  — added to weighted value sum
        """
        device = Q.device
        B, H, T_q, d = Q.shape
        d_mat = self._distance_matrix(T, device)   # [T, T], values in [0, lmax]

        # ── Score bias: Q_i · a^K_{i-j} ─────────────────────────────────────
        # q_rel[b,h,i,d] = Q[b,h,i,:] · w_k[d,:]   →   [B, H, T, lmax+1]
        q_rel = torch.matmul(Q, self.w_k.T)

        # Gather: rel_score_bias[b,h,i,j] = q_rel[b,h,i, d_mat[i,j]]
        # gather along last dim (lmax+1) using index d_mat expanded to [B,H,T,T]
        idx = d_mat.unsqueeze(0).unsqueeze(0).expand(B, H, T_q, T)
        rel_score_bias = torch.gather(q_rel, dim=-1, index=idx)   # [B, H, T, T]

        # ── Value bias: a^V_{i-j} = w_v[ d_mat[i,j] ] ───────────────────────
        a_v = self.w_v[d_mat]   # [T, T, d_qkv]

        return rel_score_bias, a_v


class MaskedMultiHeadAttention(nn.Module):
    """Multi-head attention with optional shared relative PE and causal mask.

    Used for:
      - Self-attention within each stream  → pass rel_pe, causal mask
      - Cross-attention between streams    → rel_pe=None, causal mask

    No output projection after head concatenation (CT paper simplification).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.1,
        rel_pe: Optional[RelativePositionalEncoding] = None,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_qkv = d_model // n_heads
        self.rel_pe = rel_pe

        self.W_q = nn.Linear(d_model, d_model, bias=True)
        self.W_k = nn.Linear(d_model, d_model, bias=True)
        self.W_v = nn.Linear(d_model, d_model, bias=True)
        self.attn_drop = nn.Dropout(dropout)   # attentional dropout (DropAttention)

    def forward(
        self,
        query: torch.Tensor,                        # [B, T_q, d_model]
        key: torch.Tensor,                          # [B, T_k, d_model]
        value: torch.Tensor,                        # [B, T_k, d_model]
        mask: Optional[torch.Tensor] = None,        # [T_q, T_k] bool — True = mask out
    ) -> torch.Tensor:                              # [B, T_q, d_model]
        B, T_q, _ = query.shape
        T_k = key.shape[1]
        H, D = self.n_heads, self.d_qkv

        def split_heads(x: torch.Tensor) -> torch.Tensor:
            return x.reshape(B, -1, H, D).transpose(1, 2)   # [B, H, T, D]

        Q = split_heads(self.W_q(query))   # [B, H, T_q, D]
        K = split_heads(self.W_k(key))     # [B, H, T_k, D]
        V = split_heads(self.W_v(value))   # [B, H, T_k, D]

        # Standard scaled dot-product scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(D)   # [B, H, T_q, T_k]

        # Relative PE bias on scores (self-attention only, requires T_q == T_k)
        a_v: Optional[torch.Tensor] = None
        if self.rel_pe is not None and T_q == T_k:
            rel_bias, a_v = self.rel_pe.get_biases(Q, T_q)
            scores = scores + rel_bias / math.sqrt(D)

        # Apply causal / padding mask: masked positions → −∞ (zero after softmax)
        if mask is not None:
            scores = scores.masked_fill(
                mask.unsqueeze(0).unsqueeze(0),   # [1, 1, T_q, T_k]
                float('-inf'),
            )

        attn = F.softmax(scores, dim=-1)    # [B, H, T_q, T_k]
        attn = self.attn_drop(attn)         # attentional dropout

        # Weighted sum of values
        out = torch.matmul(attn, V)         # [B, H, T_q, D]

        # Add relative value bias: o_i += Σ_j α_ij · a^V_{ij}
        if a_v is not None:
            # a_v: [T_q, T_k, D], attn: [B, H, T_q, T_k]
            rel_v = torch.einsum('bhij,ijd->bhid', attn, a_v)   # [B, H, T_q, D]
            out = out + rel_v

        # Concatenate heads (no output projection — CT paper simplification)
        return out.transpose(1, 2).reshape(B, T_q, H * D)       # [B, T_q, d_model]
