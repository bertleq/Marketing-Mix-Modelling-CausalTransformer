"""Dataset and data utilities for the CT-MMM.

Data conventions
----------------
spend:    [N, T, K]   raw spend per (market, week, channel)   — un-normalised
controls: [N, T, C]   control variables (price index, seasonality features, …)
outcomes: [N, T, n_y] target variables (sales, revenue, conversions, …)
static:   [N, S]      static market/brand features            — optional
text_emb: [K, D_text] pre-computed text creative embedding per channel  — optional
img_emb:  [K, D_img]  pre-computed image creative embedding per channel — optional

N = number of markets (batch dimension)
T = number of weeks (156 for 3 years of weekly data)
K = number of media channels

Normalisation
-------------
- spend:    divided by per-channel *training* max → [0, 1]
- controls: z-scored per feature using *training* mean and std
- outcomes: z-scored per variable using *training* mean and std

Normalisation statistics are computed on the training split and propagated to
validation and test splits so that no information leaks from future data.

Creative embeddings are NOT normalised (they are already in a meaningful embedding
space; normalisation would destroy the relative structure between channels).
"""

from typing import Dict, Optional, Tuple

import torch
from torch.utils.data import DataLoader, Dataset


class MMMDataset(Dataset):
    """PyTorch Dataset for Media Mix Modeling.

    Each item is one market's full time series (shape [T, *]).
    Creative embeddings (text_emb, img_emb) are stored as dataset-level attributes
    and NOT included in __getitem__ — they are the same for all markets and should
    be passed separately to the model.  The trainer reads them from dataset.text_emb
    and dataset.img_emb.
    """

    def __init__(
        self,
        spend: torch.Tensor,                        # [N, T, K]  raw spend
        controls: torch.Tensor,                     # [N, T, C]
        outcomes: torch.Tensor,                     # [N, T, n_y]
        static: Optional[torch.Tensor] = None,      # [N, S]
        text_emb: Optional[torch.Tensor] = None,    # [K, D_text]
        img_emb: Optional[torch.Tensor] = None,     # [K, D_img]
        # Normalisation statistics (from training split; if None, computed here)
        spend_max: Optional[torch.Tensor] = None,   # [K]
        ctrl_mean: Optional[torch.Tensor] = None,   # [C]
        ctrl_std: Optional[torch.Tensor] = None,    # [C]
        out_mean: Optional[torch.Tensor] = None,    # [n_y]
        out_std: Optional[torch.Tensor] = None,     # [n_y]
    ):
        self.N, self.T, self.K = spend.shape

        # ── Normalise spend to [0, 1] per channel ────────────────────────────
        if spend_max is None:
            spend_max = spend.reshape(-1, self.K).max(dim=0).values.clamp(min=1e-8)
        self.spend_max = spend_max
        self.spend = spend / spend_max.unsqueeze(0).unsqueeze(0)        # [N, T, K]

        # ── Z-score controls ──────────────────────────────────────────────────
        ctrl_flat = controls.reshape(-1, controls.shape[-1])
        if ctrl_mean is None:
            ctrl_mean = ctrl_flat.mean(dim=0)
        if ctrl_std is None:
            ctrl_std = ctrl_flat.std(dim=0).clamp(min=1e-8)
        self.ctrl_mean, self.ctrl_std = ctrl_mean, ctrl_std
        self.controls = (controls - ctrl_mean) / ctrl_std               # [N, T, C]

        # ── Z-score outcomes ──────────────────────────────────────────────────
        out_flat = outcomes.reshape(-1, outcomes.shape[-1])
        if out_mean is None:
            out_mean = out_flat.mean(dim=0)
        if out_std is None:
            out_std = out_flat.std(dim=0).clamp(min=1e-8)
        self.out_mean, self.out_std = out_mean, out_std
        self.outcomes = (outcomes - out_mean) / out_std                 # [N, T, n_y]

        self.static  = static
        self.text_emb = text_emb    # [K, D_text] or None — dataset-level attribute
        self.img_emb  = img_emb     # [K, D_img]  or None — dataset-level attribute

    def __len__(self) -> int:
        return self.N

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item: Dict[str, torch.Tensor] = {
            'spend':    self.spend[idx],      # [T, K]
            'controls': self.controls[idx],   # [T, C]
            'outcomes': self.outcomes[idx],   # [T, n_y]
        }
        if self.static is not None:
            item['static'] = self.static[idx]   # [S]
        return item

    # ── Inverse normalisation ─────────────────────────────────────────────────

    def denorm_outcomes(self, y_norm: torch.Tensor) -> torch.Tensor:
        """Convert z-scored predictions back to original scale."""
        s = self.out_std.to(y_norm.device)
        m = self.out_mean.to(y_norm.device)
        return y_norm * s + m

    def denorm_spend(self, spend_norm: torch.Tensor) -> torch.Tensor:
        """Convert [0,1]-normalised spend back to original scale (£/$)."""
        return spend_norm * self.spend_max.to(spend_norm.device)

    # ── Temporal train / val / test split ─────────────────────────────────────

    def temporal_split(
        self,
        val_weeks: int = 12,
        test_weeks: int = 12,
    ) -> Tuple['MMMDataset', 'MMMDataset', 'MMMDataset']:
        """Split data along the time axis (no shuffling — temporal integrity preserved).

        Normalisation statistics are computed on the *training slice* and propagated
        to validation and test, preventing any future data leakage.
        """
        T = self.T
        train_end = T - val_weeks - test_weeks
        val_end   = T - test_weeks

        # Recover raw tensors (un-normalised) for clean re-splitting
        spend_raw = self.spend    * self.spend_max
        ctrl_raw  = self.controls * self.ctrl_std  + self.ctrl_mean
        out_raw   = self.outcomes * self.out_std   + self.out_mean

        common = dict(
            static=self.static,
            text_emb=self.text_emb,
            img_emb=self.img_emb,
        )
        stats = dict(
            spend_max=self.spend_max,
            ctrl_mean=self.ctrl_mean, ctrl_std=self.ctrl_std,
            out_mean=self.out_mean,   out_std=self.out_std,
        )

        train = MMMDataset(
            spend_raw[:, :train_end],
            ctrl_raw[:, :train_end],
            out_raw[:, :train_end],
            **common, **stats,
        )
        val = MMMDataset(
            spend_raw[:, train_end:val_end],
            ctrl_raw[:, train_end:val_end],
            out_raw[:, train_end:val_end],
            **common, **stats,
        )
        test = MMMDataset(
            spend_raw[:, val_end:],
            ctrl_raw[:, val_end:],
            out_raw[:, val_end:],
            **common, **stats,
        )
        return train, val, test


def make_dataloader(
    dataset: MMMDataset,
    batch_size: int,
    shuffle: bool = True,
    num_workers: int = 0,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )
