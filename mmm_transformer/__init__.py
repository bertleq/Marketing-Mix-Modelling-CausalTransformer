"""CT-MMM: Causal Transformer for Media Mix Modeling.

Adapts the Causal Transformer (Melnychuk et al., ICML 2022) to MMM by:
  - Replacing adstock / saturation operators with a learned deep transformer
  - Encoding spend as per-channel tokens with Fourier positional embeddings
  - Supporting text and image creative embeddings per channel
  - Training with a continuous-spend CDC loss to remove confounding bias
  - Estimating per-channel causal effects via ATE (hold-out or budget shift)
  - Optional MAP prior via gradient-based sign constraints or Gaussian ROI prior

Quickstart
----------
    from mmm_transformer import MMMConfig, CausalTransformerMMM, MMMDataset
    from mmm_transformer import MMMTrainer, ATEEstimator, BudgetScenario

    cfg = MMMConfig(n_channels=20, n_controls=8)
    model = CausalTransformerMMM(cfg)

    dataset = MMMDataset(spend, controls, outcomes)
    train_ds, val_ds, test_ds = dataset.temporal_split()

    trainer = MMMTrainer(model, cfg, device='cuda')
    trainer.fit(train_ds, val_ds, n_epochs=200)

    ate = ATEEstimator(trainer.ema.model)
    result = ate.channel_attribution(spend, controls, outcomes)
    print(result['attribution_pct'])   # % sales attributed to each channel
"""

from .config import MMMConfig
from .model import CausalTransformerMMM
from .ate import ATEEstimator, BudgetScenario
from .data import MMMDataset, make_dataloader
from .trainer import MMMTrainer
from .losses import factual_outcome_loss, cdc_loss_continuous, MAPPriorLoss

__all__ = [
    # Core
    'MMMConfig',
    'CausalTransformerMMM',
    # Training
    'MMMTrainer',
    # Data
    'MMMDataset',
    'make_dataloader',
    # Causal inference
    'ATEEstimator',
    'BudgetScenario',
    # Losses (exposed for custom training loops)
    'factual_outcome_loss',
    'cdc_loss_continuous',
    'MAPPriorLoss',
]
