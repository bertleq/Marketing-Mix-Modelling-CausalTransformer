"""Input encoders for the Causal Transformer MMM.

Three encoding stages before the main transformer blocks:

1. ChannelTokenizer
   Builds one token per channel at each time step:

     token_{k,t} = channel_emb[k]                         # learned channel identity
                 + spend_proj( fourier( spend_{k,t} ) )    # Fourier PE of spend value
                 + text_proj[k]                            # optional, static per channel
                 + img_proj[k]                             # optional, static per channel

   The "Fourier Positional Embedding" encodes the *numerical spend value* into each
   channel token, analogous to how NeRF encodes 3-D coordinates.  The channel_emb
   plays the role of "which channel" and the Fourier features encode "how much".

2. ChannelAttention
   Full (non-causal) self-attention across the K channel tokens within each time step.
   Captures cross-channel spend interactions (e.g. TV + digital synergy).

3. After mean-pooling over K, the result feeds into the treatment stream A of the CT.
"""

import math
from typing import Optional

import torch
import torch.nn as nn

from .config import MMMConfig


# ── Fourier spend encoding ────────────────────────────────────────────────────

class FourierSpendEncoding(nn.Module):
    """Encode a scalar spend value ∈ [0, 1] as log-spaced Fourier features.

    output_dim = 2 * n_freqs   (sin and cos at each frequency)

    Frequencies are log-spaced: f_i = 2^(i * max_log_freq / (n_freqs-1))
    so the model sees patterns at many scales from slow (DC) to fast oscillations.
    """

    def __init__(self, n_freqs: int = 16, max_log_freq: float = 4.0):
        super().__init__()
        freqs = 2.0 ** torch.linspace(0.0, max_log_freq, n_freqs)  # [n_freqs]
        self.register_buffer('freqs', freqs)
        self.output_dim = 2 * n_freqs

    def forward(self, spend: torch.Tensor) -> torch.Tensor:
        """
        spend: [...] — normalized spend ∈ [0, 1]
        returns: [..., 2 * n_freqs]
        """
        x = spend.unsqueeze(-1) * self.freqs * (2.0 * math.pi)  # [..., n_freqs]
        return torch.cat([torch.sin(x), torch.cos(x)], dim=-1)   # [..., 2*n_freqs]


# ── Channel tokenizer ─────────────────────────────────────────────────────────

class ChannelTokenizer(nn.Module):
    """Build one token per (channel, time) pair.

    token_{k,t} = channel_emb[k]
                + spend_proj( fourier(spend_{k,t}) )
                [+ text_proj[k]]   if text embeddings provided
                [+ img_proj[k] ]   if image embeddings provided

    - channel_emb: learned embedding capturing channel identity (static)
    - Fourier features: encode the *numerical spend value* as a rich continuous PE
    - text_proj / img_proj: project pre-computed creative embeddings into d_model space

    Input:
        spend:    [B, T, K]   normalized spend ∈ [0, 1]
        text_emb: [K, D_text] pre-computed text embedding per channel (optional)
        img_emb:  [K, D_img]  pre-computed image embedding per channel (optional)
    Output:
        tokens:   [B, T, K, d_model]
    """

    def __init__(self, config: MMMConfig):
        super().__init__()
        K = config.n_channels
        d = config.d_model
        p = config.creative_proj_dim

        # Channel identity (which channel)
        self.channel_emb = nn.Embedding(K, d)

        # Spend value → Fourier features → project to d_model
        self.fourier = FourierSpendEncoding(config.n_fourier_freqs, config.max_log_freq)
        self.spend_proj = nn.Sequential(
            nn.Linear(self.fourier.output_dim, d),
            nn.LayerNorm(d),
        )

        # Optional creative projectors (2-layer MLP to allow non-linear mixing)
        self.use_text = config.text_emb_dim > 0
        self.use_img = config.image_emb_dim > 0

        if self.use_text:
            self.text_proj = nn.Sequential(
                nn.Linear(config.text_emb_dim, p),
                nn.GELU(),
                nn.Linear(p, d),
                nn.LayerNorm(d),
            )
        if self.use_img:
            self.img_proj = nn.Sequential(
                nn.Linear(config.image_emb_dim, p),
                nn.GELU(),
                nn.Linear(p, d),
                nn.LayerNorm(d),
            )

        self.out_norm = nn.LayerNorm(d)

    def forward(
        self,
        spend: torch.Tensor,                        # [B, T, K]
        text_emb: Optional[torch.Tensor] = None,    # [K, D_text]
        img_emb: Optional[torch.Tensor] = None,     # [K, D_img]
    ) -> torch.Tensor:
        """Returns [B, T, K, d_model]."""
        B, T, K = spend.shape
        device = spend.device

        # Channel identity embedding [K, d] → [B, T, K, d]
        ch_ids = torch.arange(K, device=device)
        tokens = self.channel_emb(ch_ids)                              # [K, d]
        tokens = tokens.unsqueeze(0).unsqueeze(0).expand(B, T, K, -1) # [B, T, K, d]

        # Fourier spend encoding: adds the *value* of spend as a Fourier PE
        ff = self.fourier(spend)           # [B, T, K, 2*n_freqs]
        tokens = tokens + self.spend_proj(ff)

        # Static creative embeddings broadcast over B and T
        if self.use_text and text_emb is not None:
            tokens = tokens + self.text_proj(text_emb).unsqueeze(0).unsqueeze(0)

        if self.use_img and img_emb is not None:
            tokens = tokens + self.img_proj(img_emb).unsqueeze(0).unsqueeze(0)

        return self.out_norm(tokens)       # [B, T, K, d]


# ── Cross-channel attention ───────────────────────────────────────────────────

class ChannelAttention(nn.Module):
    """Non-causal self-attention across K channels within each time step.

    At time t, all K channel tokens can attend to each other freely — there is no
    temporal ordering between channels.  This captures cross-channel interactions:
    high TV spend and high digital spend at the same week may interact synergistically.

    After this layer, we mean-pool over K to obtain the treatment stream [B, T, d_model].

    Input/output: [B, T, K, d_model]
    """

    def __init__(self, config: MMMConfig):
        super().__init__()
        d = config.d_model
        # Standard MHA (no causal mask, batch_first)
        self.attn = nn.MultiheadAttention(
            embed_dim=d,
            num_heads=config.n_channel_heads,
            dropout=config.dropout,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(d)
        self.ff = nn.Sequential(
            nn.Linear(d, d * 2),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(d * 2, d),
        )
        self.norm2 = nn.LayerNorm(d)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens: [B, T, K, d] → [B, T, K, d]"""
        B, T, K, d = tokens.shape
        x = tokens.reshape(B * T, K, d)       # treat each time step as an independent batch

        # Self-attention across K channels (no mask needed)
        attn_out, _ = self.attn(x, x, x)
        x = self.norm1(x + attn_out)
        x = self.norm2(x + self.ff(x))

        return x.reshape(B, T, K, d)
